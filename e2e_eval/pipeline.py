# -*- coding: utf-8 -*-
"""评测流水线 CLI。

用法（在仓库根目录）：
  python -m e2e_eval.pipeline init-config                 # 生成示例配置
  python -m e2e_eval.pipeline freeze-split                # 冻结 train/test 划分
  python -m e2e_eval.pipeline build-retrieval             # 离线校准检索（需嵌入）
  python -m e2e_eval.pipeline run                         # 端到端推理
  python -m e2e_eval.pipeline judge                       # 答案判定
  python -m e2e_eval.pipeline report                      # 汇总报告
  python -m e2e_eval.pipeline smoke                       # 离线冒烟（Mock，不需 API）
公共参数：--config e2e_config.yaml
"""

import argparse
import asyncio
import json
import os
import re
import sys

from . import __version__
from .config import (DEFAULTS, deep_merge, load_config, write_example_config,
                     abs_path)
from .data import (Catalog, freeze_split, load_corpus, load_split,
                   select_eval_instances)
from .judge import judge_record, judge_with_llm
from .llm import make_client
from .methods import METHOD_NAMES, run_instance
from .retrieval import build as build_retrieval, load_cache
from .stats import write_reports


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)


def _load_done(path: str, retry_failed: bool) -> set:
    """读取已完成的 instance_id（断点续跑）。"""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if retry_failed and rec.get("status") == "ok":
                done.add(rec["instance_id"])
            elif not retry_failed:
                done.add(rec["instance_id"])
    return done


def _enabled_methods(cfg: dict) -> list:
    return [m for m in METHOD_NAMES
            if cfg["methods"].get(m, {}).get("enabled", True)]


# ---------------- run ----------------
async def _run_one(client, cfg, instance, assets, method, out_path, lock,
                   counter, total, label, progress_every=1):
    try:
        rec = await run_instance(method, client, cfg, instance, assets)
    except Exception as exc:  # noqa: BLE001 —— 单实例异常不中断整体
        rec = {"instance_id": instance["instance_id"],
               "dataset": instance["dataset"], "model": client.name,
               "method": method, "status": "api_fail",
               "error": f"{type(exc).__name__}: {exc}"[:300]}
    async with lock:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counter[0] += 1
        n = counter[0]
        if n % progress_every == 0 or n == total:
            lat = rec.get("latency_ms_total")
            lat_s = f"{lat/1000:.0f}s" if isinstance(lat, (int, float)) else "-"
            print(f"  [{label}] {n}/{total} done "
                  f"({rec.get('status', '?')}, {lat_s}, "
                  f"{rec.get('instance_id', '?')})", flush=True)
    return rec


async def _run_file_pool(client, cfg, instances, assets, method, out_path,
                         label, window, progress_every=1):
    """worker 池：同时最多 window 个实例在跑，每实例完成即打印进度。"""
    lock = asyncio.Lock()
    queue = asyncio.Queue()
    for inst in instances:
        queue.put_nowait(inst)
    counter, total = [0], len(instances)

    async def worker():
        while True:
            try:
                inst = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await _run_one(client, cfg, inst, assets, method, out_path,
                           lock, counter, total, label, progress_every)

    n_worker = max(1, min(window, len(instances)))
    await asyncio.gather(*[worker() for _ in range(n_worker)])


async def cmd_run(cfg: dict, args):
    run_dir = abs_path(cfg, cfg["run"]["dir"])
    runs_dir = os.path.join(run_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    manifest = load_split(cfg)
    instances = select_eval_instances(cfg, manifest)
    if args.limit:
        instances = instances[: args.limit]
    print(f"评测实例：{len(instances)} 条 "
          f"(sample_per_dataset={cfg['run']['sample_per_dataset']})")

    if args.smoke:
        models = [{"name": "__mock__"}]
        defaults = cfg["llm_defaults"]
    else:
        models = cfg["models"]
        defaults = cfg["llm_defaults"]
        wanted = args.models.split(",") if args.models else None
        if wanted:
            models = [m for m in models if m["name"] in wanted]
        if not models:
            sys.exit("没有可用的模型配置（检查 --models / config.models）")

    methods = args.methods.split(",") if args.methods else _enabled_methods(cfg)
    unknown = set(methods) - set(METHOD_NAMES)
    if unknown:
        sys.exit(f"未知方法: {unknown}；可选: {METHOD_NAMES}")

    assets = {"catalog": Catalog(load_corpus(cfg)), "topk_cache": {},
              "retrieval_meta": {}}
    if "calibration" in methods:
        cache, meta = load_cache(cfg, smoke=args.smoke)
        assets["topk_cache"] = cache
        assets["retrieval_meta"] = meta
        print(f"top-K 缓存：{len(cache)} 实例；"
              f"摊销检索延迟 {meta.get('per_query_search_ms', '?')}ms/query")

    window = int(getattr(args, "window", 0) or
                 cfg["llm_defaults"].get("instance_window", 16))
    progress_every = int(getattr(args, "progress_every", 1) or 1)
    print(f"调度：每 (model×method) 实例窗口 = {window}，"
          f"API 并发 = {cfg['llm_defaults']['concurrency']}，"
          f"进度每 {progress_every} 条打印")
    jobs = []
    for model_cfg in models:
        client = make_client(model_cfg, defaults)
        for method in methods:
            label = f"{_safe_name(client.name)}__{method}"
            out_path = os.path.join(runs_dir, label + ".jsonl")
            done = _load_done(out_path, args.retry_failed)
            todo = [i for i in instances if i["instance_id"] not in done]
            print(f"[{label}] 待运行 {len(todo)}/{len(instances)} "
                  f"(已完成 {len(done)})")
            if not todo:
                continue
            jobs.append(_run_file_pool(client, cfg, todo, assets, method,
                                       out_path, label, window,
                                       progress_every))
    if not jobs:
        print("所有 (model × method) 均已完成。")
        return
    await asyncio.gather(*jobs)
    print("推理完成（失败记录可用 --retry-failed 重试）")


# ---------------- judge ----------------
async def cmd_judge(cfg: dict, args):
    from .data import load_instances
    run_dir = abs_path(cfg, cfg["run"]["dir"])
    runs_dir, judged_dir = os.path.join(run_dir, "runs"), os.path.join(run_dir, "judged")
    os.makedirs(judged_dir, exist_ok=True)
    all_instances = {i["instance_id"]: i for i in load_instances(cfg)}
    judge_cfg = cfg["judge"]
    use_llm = args.judge_llm or judge_cfg["judge_llm"].get("enabled", False)
    judge_client = None
    if use_llm:
        jname = judge_cfg["judge_llm"].get("model")
        jm = next((m for m in cfg["models"] if m["name"] == jname), None)
        if jm is None:
            sys.exit(f"判官模型 {jname} 不在 models 列表中")
        judge_client = make_client(jm, cfg["llm_defaults"])
        print(f"判官 LLM：{jname}")

    sem = asyncio.Semaphore(8)

    async def judge_one(rec, out_path):
        async with sem:
            inst = all_instances.get(rec["instance_id"])
            if inst is None:
                verdict = {"verdict": "incorrect", "rule": "instance_missing",
                           "by": "rule", "detail": ""}
            else:
                verdict = await asyncio.to_thread(
                    judge_record, rec, inst, judge_cfg)
            if verdict["verdict"] == "needs_judge" and judge_client is not None:
                ok = await judge_with_llm(
                    judge_client, inst, rec.get("answer") or "")
                if ok is not None:
                    verdict = {"verdict": "correct" if ok else "incorrect",
                               "rule": verdict["rule"], "by": "judge_llm",
                               "detail": verdict["detail"]}
            rec = dict(rec)
            rec["judge"] = verdict
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    jobs = []
    for fn in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        if not fn.endswith(".jsonl"):
            continue
        model_method = fn[:-6]
        if args.models and not model_method.split("__")[0] in args.models.split(","):
            continue
        if args.methods and not model_metric_method_ok(model_method, args.methods):
            continue
        out_path = os.path.join(judged_dir, fn)
        done = _load_done(out_path, retry_failed=False)
        latest = {}
        with open(os.path.join(runs_dir, fn), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest[rec["instance_id"]] = rec  # 同实例保留最后一条
        for rec in latest.values():
            if rec["instance_id"] not in done:
                jobs.append(judge_one(rec, out_path))
    if not jobs:
        print("没有待判定记录。")
        return
    print(f"待判定 {len(jobs)} 条 ...")
    await asyncio.gather(*jobs)
    print("判定完成。运行 report 生成汇总。")


def model_metric_method_ok(model_method: str, methods_csv: str) -> bool:
    return model_method.split("__")[-1] in methods_csv.split(",")


# ---------------- 各子命令 ----------------
def main():
    p = argparse.ArgumentParser(
        prog="e2e_eval.pipeline", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", default="e2e_config.yaml")
        return sp

    sp = add("init-config", "生成示例配置文件")
    sp.add_argument("--out", default="e2e_config.yaml")

    add("freeze-split", "冻结 train/test 划分").add_argument("--force", action="store_true")

    sp = add("build-retrieval", "离线校准检索，产出 top-K 缓存")
    sp.add_argument("--smoke", action="store_true", help="用合成嵌入冒烟")

    sp = add("run", "端到端推理（5 种方法）")
    sp.add_argument("--models", default=None, help="逗号分隔的模型 name")
    sp.add_argument("--methods", default=None, help="逗号分隔的方法名")
    sp.add_argument("--limit", type=int, default=0, help="限制实例数（调试）")
    sp.add_argument("--retry-failed", action="store_true",
                    help="重试此前 api_fail/parse_fail 的实例")
    sp.add_argument("--window", type=int, default=0,
                    help="每 (model×method) 同时在跑的实例数（默认取配置 instance_window=16；"
                         "低于 API 并发数会降低总速度）")
    sp.add_argument("--progress-every", type=int, default=1,
                    help="每完成 N 条实例打印一次进度（默认 1）")
    sp.add_argument("--smoke", action="store_true", help="Mock 客户端冒烟")

    sp = add("judge", "答案判定")
    sp.add_argument("--models", default=None)
    sp.add_argument("--methods", default=None)
    sp.add_argument("--judge-llm", action="store_true",
                    help="对规则无法判定的记录启用判官 LLM")

    add("report", "生成汇总报告")

    sp = add("smoke", "离线全链路冒烟（无需 API key）")
    sp.add_argument("--n-per-dataset", type=int, default=2)

    args = p.parse_args()

    if args.cmd == "init-config":
        write_example_config(args.out)
        return

    cfg = load_config(args.config)

    if args.cmd == "freeze-split":
        freeze_split(cfg, force=args.force)
    elif args.cmd == "build-retrieval":
        build_retrieval(cfg, smoke=args.smoke)
    elif args.cmd == "run":
        if args.smoke:
            cfg = deep_merge(cfg, {"run": {
                "sample_per_dataset": args.n_per_dataset
                if hasattr(args, "n_per_dataset") else 2}})
        asyncio.run(cmd_run(cfg, args))
    elif args.cmd == "judge":
        asyncio.run(cmd_judge(cfg, args))
    elif args.cmd == "report":
        write_reports(cfg)
    elif args.cmd == "smoke":
        cfg = deep_merge(cfg, {"run": {"dir": "results/e2e_smoke"}})
        print(f"== smoke（独立目录 {cfg['run']['dir']}）==")
        print("== smoke: freeze-split ==")
        freeze_split(cfg, force=False)
        print("== smoke: build-retrieval（合成嵌入）==")
        if not os.path.exists(os.path.join(
                abs_path(cfg, cfg["run"]["dir"]), "smoke_topk_cache.json")):
            build_retrieval(cfg, smoke=True)
        else:
            print("top-K 缓存已存在，跳过")
        cfg = deep_merge(cfg, {"run": {"sample_per_dataset": args.n_per_dataset}})
        args.smoke, args.models, args.methods = True, None, None
        args.limit, args.retry_failed = 0, False
        print("== smoke: run（Mock）==")
        asyncio.run(cmd_run(cfg, args))
        print("== smoke: judge ==")
        args.judge_llm = False
        asyncio.run(cmd_judge(cfg, args))
        print("== smoke: report ==")
        write_reports(cfg)


if __name__ == "__main__":
    main()
