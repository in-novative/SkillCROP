# -*- coding: utf-8 -*-
"""数据加载、split 冻结、技能目录分页与 skill 渲染。"""

import hashlib
import json
import os
import random
from collections import defaultdict

from .config import abs_path


# ---------------- 基础加载 ----------------
def load_corpus(cfg: dict) -> list:
    path = abs_path(cfg, cfg["data"]["corpus_path"])
    with open(path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    for s in corpus:
        for k in ("skill_id", "name", "description", "content"):
            if k not in s:
                raise ValueError(f"corpus 缺少字段 {k}")
    return corpus


def load_instances(cfg: dict, datasets=None) -> list:
    """加载实例（可只取部分数据集），按 dataset 分组保持文件顺序。"""
    inst_dir = abs_path(cfg, cfg["data"]["instances_dir"])
    names = datasets or cfg["data"]["datasets"]
    instances = []
    for name in names:
        path = os.path.join(inst_dir, f"{name}.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for d in data:
            d.setdefault("dataset", name)
        instances.extend(data)
    ids = [d["instance_id"] for d in instances]
    if len(set(ids)) != len(ids):
        raise ValueError("instance_id 存在重复")
    return instances


# ---------------- split 冻结 ----------------
def freeze_split(cfg: dict, force: bool = False) -> dict:
    """生成冻结的 train/test 划分（按 instance_id），写入 JSON。"""
    out_path = abs_path(cfg, cfg["split"]["path"])
    if os.path.exists(out_path) and not force:
        print(f"split 已存在，跳过：{out_path}")
        return load_split(cfg)

    instances = load_instances(cfg)
    ids = sorted(d["instance_id"] for d in instances)
    ratio = float(cfg["split"]["train_ratio"])
    seed = int(cfg["split"]["seed"])
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_train = int(len(ids) * ratio)
    n_train = min(max(n_train, 1), len(ids) - 1)
    train, test = sorted(ids[:n_train]), sorted(ids[n_train:])

    # 每数据集计数（供核对）
    counts = defaultdict(lambda: {"train": 0, "test": 0})
    ds_of = {d["instance_id"]: d["dataset"] for d in instances}
    for q in train:
        counts[ds_of[q]]["train"] += 1
    for q in test:
        counts[ds_of[q]]["test"] += 1

    manifest = {
        "meta": {
            "train_ratio": ratio, "seed": seed,
            "n_train": len(train), "n_test": len(test),
            "all_ids_sha256": hashlib.sha256(
                json.dumps(sorted(ids)).encode()).hexdigest(),
            "dataset_counts": dict(counts),
        },
        "train_query_ids": train,
        "test_query_ids": test,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"split 已冻结：train={len(train)} test={len(test)} → {out_path}")
    for ds, c in sorted(counts.items()):
        print(f"  {ds}: train={c['train']} test={c['test']}")
    return manifest


def load_split(cfg: dict) -> dict:
    path = abs_path(cfg, cfg["split"]["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"split 文件不存在：{path}。请先运行 python -m e2e_eval.pipeline freeze-split")
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    for key in ("train_query_ids", "test_query_ids"):
        if key not in manifest:
            raise ValueError(f"split 文件缺少 {key}")
    return manifest


def select_eval_instances(cfg: dict, manifest: dict) -> list:
    """取 test 划分实例，可选每数据集分层抽样。"""
    instances = load_instances(cfg)
    by_id = {d["instance_id"]: d for d in instances}
    test_ids = manifest["test_query_ids"]
    n_sample = cfg["run"].get("sample_per_dataset")
    if n_sample:
        grouped = defaultdict(list)
        for q in test_ids:
            grouped[by_id[q]["dataset"]].append(q)
        rng = random.Random(int(cfg["run"]["shuffle_seed"]))
        chosen = []
        for ds in sorted(grouped):
            pool = sorted(grouped[ds])
            take = min(n_sample, len(pool))
            chosen.extend(rng.sample(pool, take))
        selected = [by_id[q] for q in sorted(chosen)]
    else:
        selected = [by_id[q] for q in test_ids]
    # 打乱执行顺序，降低限流/时间段的系统性偏差
    rng = random.Random(int(cfg["run"]["shuffle_seed"]))
    rng.shuffle(selected)
    return selected


# ---------------- 技能目录（分页浏览） ----------------
def _domain(skill_id: str) -> str:
    return skill_id.rsplit("_", 1)[0]


class Catalog:
    """技能目录：按 skill_id 排序后全局分页，并给出分域 TOC。"""

    def __init__(self, corpus: list):
        self.skills = sorted(corpus, key=lambda s: s["skill_id"])
        self.by_id = {s["skill_id"]: s for s in self.skills}
        self.order = [s["skill_id"] for s in self.skills]
        # 分域页范围（域内连续，因排序后同域相邻）
        self.domain_ranges = []  # [(domain, start_idx, end_idx_exclusive)]
        start = 0
        for i in range(1, len(self.order) + 1):
            if i == len(self.order) or _domain(self.order[i]) != _domain(self.order[start]):
                self.domain_ranges.append(
                    (_domain(self.order[start]), start, i))
                start = i

    def n_pages(self, page_size: int) -> int:
        return (len(self.order) + page_size - 1) // page_size

    def toc_text(self, page_size: int) -> str:
        lines = ["CATALOG TABLE OF CONTENTS (sorted by skill_id):"]
        for dom, s, e in self.domain_ranges:
            p0, p1 = s // page_size + 1, (e - 1) // page_size + 1
            rng = f"page {p0}" if p0 == p1 else f"pages {p0}-{p1}"
            lines.append(f"  {dom}: {e - s} skills ({rng})")
        lines.append(f"TOTAL: {len(self.order)} skills, "
                     f"{self.n_pages(page_size)} pages ({page_size}/page)")
        return "\n".join(lines)

    def page_text(self, page_no: int, page_size: int, fmt: str = "name_desc") -> str:
        if page_no < 1 or page_no > self.n_pages(page_size):
            return f"[invalid page number: {page_no}]"
        s = (page_no - 1) * page_size
        e = min(s + page_size, len(self.order))
        lines = [f"--- PAGE {page_no}/{self.n_pages(page_size)} ---"]
        for i in range(s, e):
            sk = self.skills[i]
            if fmt == "name_only":
                lines.append(f"{sk['skill_id']} | {sk['name']}")
            else:
                desc = " ".join(sk["description"].split())  # 压缩空白
                if len(desc) > 200:
                    desc = desc[:197] + "..."
                lines.append(f"{sk['skill_id']} | {sk['name']} | {desc}")
        return "\n".join(lines)


# ---------------- skill 渲染（预算与截断） ----------------
def render_skills(skills: list, budgets: dict, skip_ids=None) -> tuple:
    """按预算渲染 skill 区文本。返回 (text, injected_ids)。

    - 单 skill 超过 skill_max_chars 时截断；
    - 总量超过 skills_total_chars 时按顺序停止（保证规则跨方法一致）；
    - skip_ids 中的 id 跳过（如浏览方法中已读过的页内摘要不特殊处理）。
    """
    skip_ids = set(skip_ids or [])
    per = int(budgets["skill_max_chars"])
    total = int(budgets["skills_total_chars"])
    blocks, injected, used = [], [], 0
    for sk in skills:
        sid = sk["skill_id"]
        if sid in skip_ids:
            continue
        content = sk["content"] or ""
        if len(content) > per:
            content = content[:per] + "\n...[truncated]"
        block = f"[Skill: {sk['name']}] (id: {sid})\n{content}"
        if used + len(block) > total:
            break
        blocks.append(block)
        injected.append(sid)
        used += len(block)
    text = "\n\n".join(blocks)
    return text, injected


def gold_and_hit(injected_ids: list, gold_ids: list) -> dict:
    inj, gold = set(injected_ids), set(gold_ids or [])
    return {
        "skill_hit": bool(inj & gold) if gold else None,
        "n_gold_injected": len(inj & gold),
        "n_gold": len(gold),
    }
