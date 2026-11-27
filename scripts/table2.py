"""Summarize all six domains using the instance-level weights in Appendix D."""
import argparse
import csv
import json
from pathlib import Path

DOMAINS = ["theoremqa", "logicbench", "toolqa", "champ", "medcalcbench", "bigcodebench"]
MODELS = ["Qwen3-4B", "Llama-3.1-8B-Instruct"]
METHODS = ["llm_direct", "oracle_skill", "bm25_select", "progressive_disclosure", "calib_top3"]


def summarize(root, model, method):
    row = {"model": model, "method": method}
    correct = total = completed = inference_records = usage_records = 0
    tokens = 0
    wall_ms = 0.0
    for domain in DOMAINS:
        cell = Path(domain) / model / method
        scores = json.loads((root / "eval" / cell.with_suffix(".json")).read_text())["metrics"]
        correct += scores["correct"]
        total += scores["total"]
        row[domain] = round(100 * scores["correct"] / scores["total"], 2) if scores["total"] else None
        with (root / "inference" / cell.with_suffix(".jsonl")).open() as stream:
            for line in stream:
                record = json.loads(line)
                inference_records += 1
                if record.get("error"):
                    continue
                completed += 1
                meta = record.get("meta") or {}
                usage = meta.get("usage") or {}
                if any(usage.get(k) is None for k in ("prompt_tokens", "completion_tokens")):
                    continue
                if meta.get("instance_wall_ms") is None:
                    continue
                wall_ms += meta["instance_wall_ms"]
                tokens += usage["prompt_tokens"] + usage["completion_tokens"]
                usage_records += 1
    complete_cost = completed > 0 and usage_records == completed
    row.update(correct=correct, evaluated=total, inference_records=inference_records, completed=completed,
               cost_records=usage_records, overall_pct=round(100 * correct / total, 2) if total else None,
               latency_s=round(wall_ms / (1000 * completed), 2) if complete_cost else None,
               mean_tokens=round(tokens / completed) if complete_cost else None)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("results/official_runs"))
    parser.add_argument("--output", type=Path, default=Path("results/table2.csv"))
    args = parser.parse_args()
    rows = [summarize(args.workspace, model, method) for model in MODELS for method in METHODS]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
