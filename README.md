# SkillCROP

Code for *SkillCROP: Regional Residual Calibration for Skill Retrieval in Large Language Model Agents*.

Queries usually describe a goal, while skill descriptions explain how to achieve it. SkillCROP groups calibration queries and estimates how their embeddings differ from those of nearby skills. It combines these regional directions into a shared projection. The embedding model stays frozen, and new queries are searched against one projected skill index.

## Run retrieval

From the repository root on Linux with Python 3.10:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
bash scripts/run_retrieval.sh
```

The downloader fetches the required files for [SRA-Bench](https://huggingface.co/datasets/WeihangSu/SRA-Bench) and [SkillRet](https://huggingface.co/datasets/ThakiCloud/SKILLRET) at fixed revisions. The retrieval run uses 5% of each benchmark’s queries for calibration and the remaining 95% for testing. Results include the data split, metrics for each query, and a summary table named `main_table.md`.

## Other experiments

| Experiment | Where to start | Output |
| --- | --- | --- |
| Retrieval (Table 1) | `bash scripts/run_retrieval.sh` | `results/table1/sra_bench/` and `results/table1/skillret/` |
| Agent task success (Table 2) | [Set up ToolQA and the two model servers](reproduction/README.md#agent-evaluation-table-2) | `results/table2.csv` |
| Ablations and mechanism analyses (Tables 3–6, Figure 2) | [Export the embeddings and run the diagnostics](reproduction/README.md#diagnostics-tables-36-and-figure-2) | Diagnostic JSON files and `results/mechanism_v2/figure2_data.csv` |

The [reproduction guide](reproduction/README.md) records data versions and explains which runs still need to be reconciled with the manuscript.

## Code

- [`calibration_pipeline.py`](calibration_pipeline.py) implements the calibration method.
- [`reproduction/`](reproduction/) contains the retrieval and agent evaluation entry points.
- [`baselines/`](baselines/) contains the comparison methods.
- [`scripts/`](scripts/) contains data, embedding export, and evaluation commands.
- [`experiments/`](experiments/) contains diagnostics and supplementary experiments.
- [`e2e_eval/`](e2e_eval/) contains the SRA-Bench agent evaluation pipeline.
