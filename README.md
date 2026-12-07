# SkillCROP

Code for *SkillCROP: Regional Residual Calibration for Skill Retrieval in Large Language Model Agents*.

SkillCROP fits a shared projection from query–skill residuals. It estimates residual directions within query clusters, then applies the same projection to the queries and the skill corpus. The embedding model stays frozen, and retrieval uses a single skill index.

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

The download script restores and checks the input files for SRA-Bench and SkillRet. The retrieval script holds out 5% of each benchmark's queries for calibration and writes a `main_table.md` under each of `results/table1/sra_bench/` and `results/table1/skillret/`.

[Reproduction guide](reproduction/README.md) covers the exact data revisions, a data preparation check, the end-to-end agent evaluation, and the diagnostic runs. It also records where the released protocols and outputs still need to be reconciled with the manuscript.

## Code

- [`calibration_pipeline.py`](calibration_pipeline.py) implements the calibration method.
- [`reproduction/`](reproduction/) contains the retrieval and agent evaluation entry points.
- [`baselines/`](baselines/) contains the comparison methods.
- [`scripts/`](scripts/) contains data, embedding export, and evaluation commands.
- [`experiments/`](experiments/) contains diagnostics and supplementary experiments.
- [`e2e_eval/`](e2e_eval/) contains the SRA-Bench agent evaluation pipeline.
