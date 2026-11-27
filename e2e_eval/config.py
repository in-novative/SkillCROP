# -*- coding: utf-8 -*-
"""配置加载与校验。所有路径相对仓库根目录（即 e2e_eval 的父目录）。"""

import copy
import os

import yaml

# ---------------- 默认配置 ----------------
DEFAULTS = {
    "data": {
        "corpus_path": "sra-bench/corpus/corpus.json",
        "instances_dir": "sra-bench/instances",
        "datasets": ["theoremqa", "logicbench", "toolqa",
                     "medcalcbench", "champ", "bigcodebench"],
    },
    "split": {
        "path": "results/e2e/split.json",
        "train_ratio": 0.5,
        "seed": 42,
    },
    "retrieval": {
        # 嵌入目录（需含 skill_embeddings.npy / query_embeddings.npy /
        # skill_ids.json / query_meta.json，由 export_embeddings.py 生成）
        "emb_dir": "embeddings_sra",
        "centering": True,
        "n_clusters": 6,
        "proj_rank": 2,
        "topk_export": 5,          # 离线缓存的检索深度
        "auto_export": False,      # 嵌入缺失时是否自动调用 export_embeddings.py
        "export_args": {
            "devices": "0",
            "skill_max_seq_length": 4096,
            "encode_batch_size": 8,
        },
        "artifact_path": "results/e2e/calib_artifact.npz",
        "cache_path": "results/e2e/topk_cache.json",
        "metrics_path": "results/e2e/retrieval_metrics.json",
    },
    "budgets": {
        "chars_per_token": 4,      # 字符→token 的近似换算
        "skill_max_chars": 16384,  # 单个 skill 正文截断（≈4k token）
        "skills_total_chars": 65536,  # 注入 skill 区总预算（≈16k token）
    },
    "llm_defaults": {
        "temperature": 0.0,
        "max_output_tokens": 4096,
        "timeout_s": 180,
        "max_retries": 3,
        "concurrency": 4,
        "repair_rounds": 1,        # 格式修复追问次数
        "instance_window": 16,     # 每 (model×method) 同时在跑的实例数（≥concurrency 可喂满服务）
    },
    "methods": {
        "direct": {"enabled": True},
        "oracle": {"enabled": True},
        "llm_selection": {
            "enabled": True,
            "page_format": "name_desc",  # name_desc | name_only
            "page_size": 300,            # 每页条目数
            "max_browse_rounds": 4,      # 浏览轮数上限（不含最终作答）
            "max_select": 5,
        },
        "progressive_disclosure": {
            "enabled": True,
            "page_size": 800,            # 第 1 层仅名称，每页条目更多
            "max_browse_rounds": 4,
            "shortlist_size": 20,        # 第 2 层候选数
            "max_select": 5,
        },
        "calibration": {
            "enabled": True,
            "topk": 3,                   # 在线注入的 skill 数
        },
    },
    "judge": {
        "numeric_rel_tol": 1e-4,
        "bigcodebench_timeout_s": 15,
        "judge_llm": {"enabled": False, "model": None},  # model 填 models 列表中的 name
    },
    "run": {
        "dir": "results/e2e",
        "sample_per_dataset": None,  # None=全部 test；整数=每数据集分层抽样
        "shuffle_seed": 123,
        "answer_raw_max_chars": 8000,
    },
    "models": [],  # 由用户填写
}

EXAMPLE_YAML = """\
# sra-bench 端到端评测配置（复制为 e2e_config.yaml 后填写模型信息）
data:
  corpus_path: sra-bench/corpus/corpus.json
  instances_dir: sra-bench/instances

split:
  path: results/e2e/split.json
  train_ratio: 0.5
  seed: 42

retrieval:
  emb_dir: embeddings_sra        # export_embeddings.py 的输出目录
  auto_export: false             # true: 嵌入缺失时自动运行 export_embeddings.py
  export_args:
    devices: "0"                 # 例如 "auto" / "0" / "0,2,4" / "cpu"
    skill_max_seq_length: 4096
    encode_batch_size: 8
  topk_export: 5                 # 离线缓存 top-5，在线可少取

budgets:
  skill_max_chars: 16384         # 单 skill 正文截断（字符）
  skills_total_chars: 65536      # skill 注入区总预算（字符）

llm_defaults:
  temperature: 0.0
  max_output_tokens: 4096
  timeout_s: 180
  max_retries: 3
  concurrency: 4

methods:
  llm_selection:
    page_format: name_desc       # 目录页格式：name_desc | name_only
    page_size: 300
    max_browse_rounds: 4
    max_select: 5
  progressive_disclosure:
    page_size: 800
    max_browse_rounds: 4
    shortlist_size: 20
    max_select: 5
  calibration:
    topk: 3                      # 在线注入的 skill 数

judge:
  numeric_rel_tol: 0.0001
  bigcodebench_timeout_s: 15
  judge_llm:
    enabled: false               # true 时需指定 judge 模型名
    model: null                  # 填 models 列表中的 name

run:
  dir: results/e2e
  sample_per_dataset: null       # null=全量 test；如 100=每数据集抽 100 条

# ============ 待测模型（由用户填写，可多个） ============
models:
  - name: my-model-a             # 文件名安全的名字
    base_url: "https://example.com/v1"
    api_key: "sk-xxxx"
    concurrency: 4               # 可选：覆盖默认并发
    max_output_tokens: 4096      # 可选：覆盖默认输出上限
  - name: my-model-b
    base_url: "https://example.com/v1"
    api_key: "sk-xxxx"
"""


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    cfg["_config_path"] = os.path.abspath(path)
    cfg["_repo_root"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    validate(cfg)
    return cfg


def abs_path(cfg: dict, rel: str) -> str:
    """把配置里的相对路径转成基于仓库根目录的绝对路径。"""
    if os.path.isabs(rel):
        return rel
    return os.path.join(cfg["_repo_root"], rel)


def validate(cfg: dict):
    if not cfg.get("models"):
        # smoke 模式允许无模型
        return
    names = set()
    for m in cfg["models"]:
        for key in ("name", "base_url", "api_key"):
            if not m.get(key):
                raise ValueError(f"models 配置缺少字段 {key}: {m}")
        if m["name"] in names:
            raise ValueError(f"模型名重复: {m['name']}")
        names.add(m["name"])
    jl = cfg["judge"]["judge_llm"]
    if jl.get("enabled"):
        if not jl.get("model"):
            raise ValueError("judge_llm.enabled=true 时必须指定 model（models 列表中的 name）")
        if jl["model"] not in {m["name"] for m in cfg["models"]}:
            raise ValueError(f"judge_llm.model={jl['model']} 不在 models 列表中")


def write_example_config(out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(EXAMPLE_YAML)
    print(f"示例配置已写入 {out_path}")
