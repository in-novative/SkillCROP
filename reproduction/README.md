# Reproducing the SkillCROP experiments

Run commands from the repository root. The [root README](../README.md#run-retrieval) sets up the Python environment and downloads the input data and embedding model. Generated files go under `results/` unless a command specifies a different output path.

## Datasets

| Dataset | Revision used by the downloader | Local input |
| --- | --- | --- |
| [SRA-Bench](https://huggingface.co/datasets/WeihangSu/SRA-Bench/tree/6143f2634eb284955ce312213bac24b582d039f3) | `6143f2634eb284955ce312213bac24b582d039f3` | `sra-bench/corpus/corpus.json`, `sra-bench/instances/` |
| [SkillRet](https://huggingface.co/datasets/ThakiCloud/SKILLRET/tree/a050ad233a504a43135bafe8cdf45574052b5729) | `a050ad233a504a43135bafe8cdf45574052b5729` | `skillret/{skills,queries,qrels}/test.jsonl` |

To check local inputs without downloading them, run `python scripts/download_data.py --verify-only`. The expected paths and SHA-256 digests are in [`data.sha256`](../data.sha256). For a manual download, put the contents of SkillRet's upstream `data/` directory directly under `skillret/`.

The three SkillRet test files in the experiment record at revision [`6583d7d2ed07644d0fb8938ed8178f3a7dc42a12`](https://huggingface.co/datasets/ThakiCloud/SKILLRET/tree/6583d7d2ed07644d0fb8938ed8178f3a7dc42a12) match the corresponding SHA-256 digests in this repository.

## Retrieval (Table 1)

`bash scripts/run_retrieval.sh` runs eleven methods over the full skill corpus, using split seed 42 and fitting seeds 42, 0, 1, 2 and 7. SRA-Bench has 270 calibration and 5,130 test queries. SkillRet has 219 and 4,173. The wrapper uses `csls_adapted`. The Python entry points also expose cross-view CSLS.

To check data preparation before encoding:

```bash
python reproduction/run_sra_bench.py --data-root sra-bench --run-dir results/prepare/sra --calibration-ratio 0.05 --stage prepare
python reproduction/run_skillret.py --data-root skillret --run-dir results/prepare/skillret --calibration-ratio 0.05 --stage prepare
```

The runs under `results/table1/` produce per-query metrics, selected settings, data splits and summary tables. Treat the generated tables as reproduction outputs. The original release recorded differences from the values in the manuscript.

## Agent evaluation (Table 2)

Use a Linux environment with an NVIDIA GPU suitable for vLLM. Set up both datasets and the Qwen embedding model first. The embedding export wrapper reads both datasets, even though the agent evaluation itself uses SRA-Bench.

```bash
python -m pip install -r requirements.txt 'vllm==0.11.0' 'openai==2.1.0' gdown -e ./external/SR-Agents
python scripts/download_toolqa.py
sha256sum -c toolqa.sha256
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
hf download meta-llama/Llama-3.1-8B-Instruct --local-dir models/Llama-3.1-8B-Instruct
hf download sentence-transformers/all-mpnet-base-v2
```

Llama requires access to its weights on Hugging Face. The last command fills the model cache for the ToolQA text retrieval tool. The ToolQA downloader places the [external corpus](https://drive.google.com/file/d/1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk/view) under `external/SR-Agents/data/external/toolqa/external_corpus/`. If you extract it manually, the `agenda/`, `dblp/` and `flights/` directories go directly under `external_corpus/`. See [`toolqa.sha256`](../toolqa.sha256) for the complete list.

```bash
bash scripts/export_paper_embeddings.sh
python -m e2e_eval.pipeline freeze-split --config e2e_config.yaml
python -m e2e_eval.pipeline build-retrieval --config e2e_config.yaml
python scripts/calib_to_official.py
bash scripts/serve_local_models.sh start
bash scripts/run_official_pipeline.sh all
python scripts/table2.py
```

The release configuration fits a centered projection (K = 6, R = 2) on 50% of the queries, then evaluates all 5,400 SRA-Bench tasks using the top three retrieved skills. The other conditions are Direct, Oracle, BM25 followed by LLM selection from 50 candidates, and BM25 followed by progressive disclosure from 50 candidates.

By default, Qwen and Llama run on GPUs 0 and 1 and ports 8001 and 8002. On one GPU, run the models in sequence:

```bash
bash scripts/serve_local_models.sh start qwen
bash scripts/run_official_pipeline.sh qwen
bash scripts/serve_local_models.sh stop qwen
LLAMA_GPU=0 bash scripts/serve_local_models.sh start llama
bash scripts/run_official_pipeline.sh llama
bash scripts/serve_local_models.sh stop llama
python scripts/table2.py
```

Inference and evaluation records go under `results/official_runs/`. Check the 60 model × method × task-domain scoring files and the number of completed inference records before using `results/table2.csv`. The summary computes task success over all scored examples and averages latency and token counts over completed inference, including incorrect answers. A cost metric stays blank when its record coverage is incomplete. Historical ToolQA scores differ from the manuscript, and the final task-level correspondence has yet to be verified.

The evaluation uses a vendored copy of [SR-Agents](https://github.com/oneal2000/SR-Agents/tree/277fd8d2bbd7d3b81a5cf4ffa6e87e18c7906e4f). Its [license](../external/SR-Agents/LICENSE) is included. This copy records latency and tokens, adapts local data paths, and modifies the BigCodeBench scoring process.

### Held-out agent evaluation

After the Table 1 run, this variant reuses its embeddings, builds a new 10% calibration split and evaluates only the 4,860 held-out queries. The wrapper starts and stops its own vLLM servers. Use GPUs that are free before starting the evaluation.

```bash
hf download sentence-transformers/all-mpnet-base-v2 --local-dir models/all-mpnet-base-v2
bash reproduction/run_sra_e2e_1to9_toolqa_cached.sh --run-dir results/heldout --prepare-only
bash reproduction/run_sra_e2e_1to9_toolqa_cached.sh --run-dir results/heldout --resume
```

## Diagnostics (Tables 3–6 and Figure 2)

```bash
hf download Qwen/Qwen3-Reranker-0.6B --local-dir models/Qwen3-Reranker-0.6B
hf download BAAI/bge-base-en-v1.5 --local-dir models/bge-base-en-v1.5
bash scripts/export_paper_embeddings.sh
bash scripts/run_diagnostics.sh
```

The wrapper runs ablations, leave-one-domain-out analysis, reranking, an encoder comparison and the Figure 2 analyses. It uses the frozen 60/20/20 diagnostic splits in [`splits/`](../splits/). The released scripts' outputs for Tables 3–6 still need a value-by-value comparison with the final manuscript. The fixed-rank and mixed-rank experiments are in [`experiments/`](../experiments/).

With the embeddings already exported, run just the Figure 2 analyses as follows:

```bash
for dataset in sra skillret; do
    python -m experiments.mechanism_v2_corruption --dataset "$dataset"
    python -m experiments.mechanism_v2_spectrum --dataset "$dataset" --n-perm 1000
done
python -m experiments.mechanism_v2_report --dataset all
```

The report writes `results/mechanism_v2/figure2_data.csv`.
