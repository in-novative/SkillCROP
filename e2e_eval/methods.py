# -*- coding: utf-8 -*-
"""五种端到端方法的实现。

所有方法共享：统一最终作答模板、预算/截断规则、格式修复追问、
token 与延迟计量口径（全部 LLM 调用计入）。
"""

import datetime
import re

from . import prompts
from .data import render_skills, gold_and_hit
from .judge import extract_answer

METHOD_NAMES = ["direct", "oracle", "llm_selection",
                "progressive_disclosure", "calibration"]


# ---------------- 工具 ----------------
def _new_call(stage, r):
    return {"stage": stage, "ok": r["ok"],
            "latency_ms": r["latency_ms"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "error": (r["error"] or "")[:300]}


def _parse_browse_reply(text):
    """解析浏览回复 -> ('page', n) | ('select', [ids]) | None"""
    m = re.search(r"^\s*PAGE\s+(\d+)", text, re.IGNORECASE | re.MULTILINE)
    if m:
        return ("page", int(m.group(1)))
    m = re.search(r"SELECT\s*[:：]\s*(.+)", text, re.IGNORECASE)
    if m:
        ids = re.findall(r"[A-Za-z0-9]+_\d+", m.group(1))
        return ("select", list(dict.fromkeys(ids)))
    return None


def _valid_ids(catalog, ids, cap):
    out = []
    for sid in ids:
        if sid in catalog.by_id and sid not in out:
            out.append(sid)
        if len(out) >= cap:
            break
    return out


# ---------------- 目录浏览循环（M3 / M4 共用） ----------------
async def _browse(client, instance, catalog, *, page_format, page_size,
                  max_rounds, max_select, level_hint, calls):
    """返回 (selected_ids, n_rounds)。轮数耗尽未选 -> 空列表。"""
    toc = catalog.toc_text(page_size)
    history, rounds = [], 0
    while rounds < max_rounds:
        msgs = prompts.browse_messages(
            instance, toc, page_size, history, max_select, level_hint)
        r = await client.chat(msgs, stage="browse")
        calls.append(_new_call("browse", r))
        rounds += 1
        if not r["ok"]:
            break  # API 失败：终止浏览（最终作答仍会尝试）
        parsed = _parse_browse_reply(r["text"])
        if parsed is None:
            # 一次格式澄清（计入轮数上限）
            history += [{"role": "assistant", "content": r["text"]},
                        {"role": "user", "content":
                         "Invalid format. Reply exactly `PAGE <n>` or "
                         "`SELECT: id1, id2, ...`."}]
            continue
        kind, val = parsed
        if kind == "select":
            return _valid_ids(catalog, val, max_select), rounds
        history += [{"role": "assistant", "content": r["text"]},
                    {"role": "user", "content":
                     catalog.page_text(val, page_size, page_format)}]
    return [], rounds


# ---------------- 最终作答（含格式修复） ----------------
async def _final_answer(client, cfg, instance, skills, calls):
    budgets = cfg["budgets"]
    skills_text, injected = render_skills(skills, budgets)
    repair = int(cfg["llm_defaults"]["repair_rounds"])
    status, answer, raw = "ok", None, ""

    r = await client.chat(
        prompts.final_answer_messages(instance, skills_text), stage="answer")
    calls.append(_new_call("answer", r))
    raw = r["text"]
    if r["ok"]:
        answer = extract_answer(instance, raw)
    else:
        status = "api_fail"

    if status == "ok" and answer is None and repair > 0:
        for _ in range(repair):
            r2 = await client.chat(
                prompts.repair_messages(instance, raw), stage="repair")
            calls.append(_new_call("repair", r2))
            raw = r2["text"] if r2["ok"] else raw
            if not r2["ok"]:
                status = "api_fail"
                break
            answer = extract_answer(instance, raw)
            if answer is not None:
                break
        if status == "ok" and answer is None:
            status = "parse_fail"
    return status, answer, raw, injected


# ---------------- 五种方法 ----------------
async def run_instance(method, client, cfg, instance, assets):
    calls = []
    catalog = assets["catalog"]
    gold = list(instance.get("skill_annotations") or [])
    selected, retrieval_ms = [], 0.0
    status = "ok"

    if method == "direct":
        pass
    elif method == "oracle":
        selected = [sid for sid in gold if sid in catalog.by_id]
    elif method == "calibration":
        topk = int(cfg["methods"]["calibration"]["topk"])
        entry = assets["topk_cache"].get(instance["instance_id"], {})
        # 缓存条目为 {topk: [...], gold: [...]}；兼容纯列表的旧格式
        selected = list(entry.get("topk", []) if isinstance(entry, dict)
                        else entry)[:topk]
        retrieval_ms = float(assets.get("retrieval_meta", {}).get(
            "per_query_search_ms", 0.0))
    elif method == "llm_selection":
        mc = cfg["methods"]["llm_selection"]
        selected, _ = await _browse(
            client, instance, catalog,
            page_format=mc["page_format"], page_size=int(mc["page_size"]),
            max_rounds=int(mc["max_browse_rounds"]),
            max_select=int(mc["max_select"]), level_hint="", calls=calls)
    elif method == "progressive_disclosure":
        mc = cfg["methods"]["progressive_disclosure"]
        short_ids, _ = await _browse(
            client, instance, catalog,
            page_format="name_only", page_size=int(mc["page_size"]),
            max_rounds=int(mc["max_browse_rounds"]),
            max_select=int(mc["shortlist_size"]),
            level_hint=("You are at level 1 (names only); you will see "
                        "descriptions of your shortlist next.\n"), calls=calls)
        shortlist = [catalog.by_id[i] for i in short_ids]
        if shortlist:
            r = await client.chat(
                prompts.shortlist_messages(
                    instance, shortlist, int(mc["max_select"])),
                stage="shortlist")
            calls.append(_new_call("shortlist", r))
            if r["ok"]:
                parsed = _parse_browse_reply(r["text"])
                if parsed and parsed[0] == "select":
                    selected = _valid_ids(catalog, parsed[1], int(mc["max_select"]))
        else:
            selected = []
    else:
        raise ValueError(f"未知方法: {method}")

    skills = [catalog.by_id[sid] for sid in selected if sid in catalog.by_id]
    status, answer, raw, injected = await _final_answer(
        client, cfg, instance, skills, calls)

    usage = {
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
    }
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    hit = gold_and_hit(injected, gold)
    return {
        "instance_id": instance["instance_id"],
        "dataset": instance["dataset"],
        "model": client.name,
        "method": method,
        "prompt_version": prompts.PROMPT_VERSION,
        "status": status,
        "answer_raw": raw[: int(cfg["run"]["answer_raw_max_chars"])],
        "answer": answer,
        "selected_skills": selected,
        "injected_skills": injected,
        "gold_skills": gold,
        "skill_hit": hit["skill_hit"],
        "n_gold_injected": hit["n_gold_injected"],
        "n_gold": hit["n_gold"],
        "calls": calls,
        "rounds": len(calls),
        "retrieval_ms": retrieval_ms,
        "latency_ms_total": round(sum(c["latency_ms"] for c in calls), 1),
        "usage": usage,
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
    }
