# -*- coding: utf-8 -*-
"""答案判定：抽取 → 分数据集规则判定 → bigcodebench 代码沙箱 → 判官 LLM 兜底。"""

import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime

# ---------------- 答案抽取 ----------------
_CODE_BLOCK = re.compile(r"```(?:[Pp]ython)?\s*\n(.*?)```", re.DOTALL)
_ANSWER_LINE = re.compile(r"Answer\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(instance: dict, text: str):
    """从模型回复中抽取最终答案；失败返回 None。"""
    if not text:
        return None
    if instance["dataset"] == "bigcodebench":
        blocks = _CODE_BLOCK.findall(text)
        code = blocks[-1].strip() if blocks else ""
        return code or None
    matches = _ANSWER_LINE.findall(text)
    if not matches:
        return None
    ans = matches[-1].strip().strip('"').strip("'").strip()
    return ans or None


# ---------------- 归一化 / 数值解析 ----------------
def _strip_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_text(s: str) -> str:
    """文本归一化：小写、去空白/引号/句尾句号/$。"""
    s = (s or "").strip().strip('"').strip("'")
    s = s.rstrip(".").strip()
    return s.lower().replace(" ", "").replace("$", "")


_NUM = re.compile(r"[-+]?\(?\d[\d,]*\.?\d*\)?(%?)")


def _to_float(s: str):
    """尽量把字符串解析为数值（支持 %、千分位、分数 a/b、负括号）。"""
    if s is None:
        return None
    t = str(s).strip().strip('"').strip("'").replace(",", "").replace("$", "")
    if not t:
        return None
    # 分数 a/b
    m = re.fullmatch(r"[-+]?\d+\.?\d*\s*/\s*[-+]?\d+\.?\d*", t)
    if m:
        try:
            a, b = t.split("/")
            if float(b) == 0:
                return None
            return float(a) / float(b)
        except ValueError:
            return None
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1]
    m = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?%?", t)
    if not m:
        return None
    try:
        v = float(t.rstrip("%"))
    except ValueError:
        return None
    if t.endswith("%"):
        v = v / 100.0
    return -v if neg else v


def _first_float(s: str):
    m = _NUM.search(str(s or ""))
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    pct = raw.endswith("%")
    raw = raw.rstrip("%").strip()
    neg = raw.startswith("(") or raw.startswith("-(")
    raw = raw.strip("()").lstrip("+")
    if raw.startswith("-"):
        neg = True
        raw = raw[1:]
    try:
        v = float(raw)
    except ValueError:
        return None
    if pct:
        v /= 100.0
    return -v if neg else v


def _bool_norm(s: str):
    t = _norm_text(s)
    if t in ("yes", "true"):
        return "yes"
    if t in ("no", "false"):
        return "no"
    return None


_DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y",
                 "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y"]


def _parse_date(s: str):
    t = _strip_ws(s)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            continue
    return None


# ---------------- 各数据集规则 ----------------
def _judge_theoremqa(ev, pred, rel_tol):
    gold, atype = ev["answer"], (ev.get("answer_type") or "").strip().lower()
    if atype in ("integer", "float"):
        g, p = _to_float(gold), _to_float(pred)
        if g is None or p is None:
            return None
        if atype == "integer" and abs(p - round(p)) > 1e-9:
            return False
        return abs(p - g) <= rel_tol * max(1.0, abs(g))
    if atype == "bool":
        g, p = _bool_norm(gold), _bool_norm(pred)
        return None if (g is None or p is None) else g == p
    if atype == "option":
        g = _norm_text(gold).strip("().")
        p = _norm_text(pred).strip("().")
        if not g or not p:
            return None
        return g == p
    if atype in ("list of integer", "list of float", "list"):
        gs = re.findall(r"[-+]?\d*\.?\d+", str(gold))
        ps = re.findall(r"[-+]?\d*\.?\d+", str(pred or ""))
        if not ps:
            return None
        if len(gs) != len(ps):
            return False
        for a, b in zip(gs, ps):
            if abs(float(a) - float(b)) > rel_tol * max(1.0, abs(float(a))):
                return False
        return True
    return None


def _judge_logicbench(instance, ev, pred):
    gold, ttype = ev["answer"], (ev.get("task_type") or "").strip().upper()
    if ttype == "BQA":
        g, p = _bool_norm(gold), _bool_norm(pred)
        return None if (g is None or p is None) else g == p
    if ttype == "MCQA":
        m = re.fullmatch(r"choice_(\d+)", _norm_text(gold))
        if not m:
            return None
        n = m.group(1)
        p = _norm_text(pred)
        if p == f"choice_{n}":
            return True
        if p == n:
            return True
        # 与选项文本匹配（选项写在题干中：choice_N: text）
        cm = re.search(rf"choice_{n}\s*[:：]\s*(.+)", instance["question"])
        if cm:
            if _norm_text(cm.group(1).split("\n")[0]) == p and p:
                return True
        return False
    return None


def _judge_champ(ev, pred):
    gold = ev["answer"]
    g, p = _to_float(gold), _to_float(pred)
    if g is not None and p is not None:
        return abs(p - g) <= 1e-6 * max(1.0, abs(g))
    if _norm_text(gold) and _norm_text(gold) == _norm_text(pred):
        return True
    return None


def _judge_toolqa(ev, pred):
    gold = ev["answer"]
    g, p = _norm_text(gold), _norm_text(pred)
    if not g or not p:
        return None
    return g == p


def _judge_medcalcbench(ev, pred):
    lo, hi = _to_float(ev.get("lower_limit")), _to_float(ev.get("upper_limit"))
    otype = (ev.get("output_type") or "").strip().lower()
    if otype == "date" or (lo is None and hi is None):
        g, p = _parse_date(ev["answer"]), _parse_date(pred or "")
        if g and p:
            return g == p
        return None if not p else _norm_text(ev["answer"]) == _norm_text(pred)
    p = _to_float(pred)
    if p is None:
        p = _first_float(pred)  # 从自由文本中取第一个数值
    if p is None:
        return None
    if lo is not None and p < lo - 1e-9:
        return False
    if hi is not None and p > hi + 1e-9:
        return False
    return True


# ---------------- bigcodebench 沙箱 ----------------
def _assemble_program(ev, gen):
    ep = ev.get("entry_point") or "task_func"
    if f"def {ep}" in gen:
        program = gen
    else:
        program = ev["code_prompt"] + "\n" + gen
    return (program + "\n\n" + ev["test"] +
            "\n\nif __name__ == '__main__':\n    unittest.main()\n")


def run_python(program: str, timeout_s: int):
    """隔离执行；返回 (passed, detail)。"""
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        env = {"PATH": "/usr/bin:/bin", "HOME": td}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path], capture_output=True,
                text=True, timeout=timeout_s, cwd=td, env=env,
                stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        err = (proc.stderr or "")[-400:].replace("\n", " | ")
        return proc.returncode == 0, err


def _judge_bigcodebench(ev, pred, timeout_s):
    if not pred:
        return None, "no code block"
    program = _assemble_program(ev, pred)
    ok, detail = run_python(program, timeout_s)
    if not ok and "IndentationError" in detail and f"def {ev.get('entry_point', 'task_func')}" not in pred:
        # 统一兜底：未缩进的函数体补一次 4 空格缩进
        import textwrap
        program = _assemble_program(
            ev, textwrap.indent(pred, "    "))
        ok, detail = run_python(program, timeout_s)
    return ok, detail


# ---------------- 判定入口 ----------------
def judge_record(record: dict, instance: dict, judge_cfg: dict) -> dict:
    """规则判定。返回 {verdict, rule, by, detail}；needs_judge 表示需判官兜底。"""
    ev = instance["eval_data"]
    pred = record.get("answer")
    ds = record["dataset"]
    if record.get("status") != "ok" or pred is None:
        return {"verdict": "incorrect", "rule": f"{ds}:no_answer",
                "by": "rule", "detail": f"status={record.get('status')}"}
    rel_tol = float(judge_cfg.get("numeric_rel_tol", 1e-4))
    detail = ""
    if ds == "theoremqa":
        v = _judge_theoremqa(ev, pred, rel_tol)
        rule = "theoremqa:type_aware"
    elif ds == "logicbench":
        v = _judge_logicbench(instance, ev, pred)
        rule = "logicbench:mcqa_bqa"
    elif ds == "champ":
        v = _judge_champ(ev, pred)
        rule = "champ:numeric_or_exact"
    elif ds == "toolqa":
        v = _judge_toolqa(ev, pred)
        rule = "toolqa:exact"
    elif ds == "medcalcbench":
        v = _judge_medcalcbench(ev, pred)
        rule = "medcalcbench:tolerance"
    elif ds == "bigcodebench":
        v, detail = _judge_bigcodebench(
            ev, pred, int(judge_cfg.get("bigcodebench_timeout_s", 15)))
        rule = "bigcodebench:exec"
    else:
        v = None
        rule = f"{ds}:unknown"
    if v is None:
        return {"verdict": "needs_judge", "rule": rule, "by": "rule",
                "detail": detail or "rule undecidable"}
    return {"verdict": "correct" if v else "incorrect",
            "rule": rule, "by": "rule", "detail": detail}


async def judge_with_llm(client, instance: dict, pred: str):
    """判官 LLM 兜底；返回 True/False/None。"""
    from . import prompts
    ev = instance["eval_data"]
    atype = (ev.get("answer_type") or ev.get("task_type")
             or ev.get("output_type") or "")
    r = await client.chat(prompts.judge_messages(
        instance["question"], str(ev.get("answer", "")), str(pred or ""),
        instance["dataset"], str(atype)), stage="judge")
    if not r["ok"]:
        return None
    m = re.search(r"VERDICT\s*[:：]\s*(yes|no)", r["text"], re.IGNORECASE)
    if not m:
        return None
    return m.group(1).lower() == "yes"
