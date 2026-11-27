# SkillCROP

《Cluster-Conditioned Residual Orthogonal Projection for Skill Retrieval in Large Language Model Agents》的代码与复现入口。以下命令从仓库根目录执行。实验入口会在运行时创建 `results/` 并写入输出。

| 论文位置 | 输入与实验范围 | 入口 | 运行后生成 |
|---|---|---|---|
| 表 1 | SRA-Bench、SkillRet，各用 5% 查询校准，其余测试 | `scripts/run_retrieval.sh` | `results/table1/{sra_bench,skillret}/main_table.md`、逐查询指标、选参和划分 |
| 表 2 | SRA-Bench 全部 5,400 条任务，两个模型、五种技能访问方式 | `scripts/run_official_pipeline.sh` | `results/official_runs/{inference,eval}` |
| 表 3–6 | 中心化与投影消融、区域子空间、留一域、重排器与 BGE 编码器诊断 | `canonical_*.py`，由 `scripts/run_diagnostics.sh` 调用 | `results/{ablation,mechanism,lodo,encoder_bge}_*.json` 等 |
| 图 2 | 锚点打乱与谱分析，使用两个冻结的诊断划分 | `scripts/mechanism_v2_*.py`，由同一诊断脚本调用 | `results/mechanism_v2/figure2_data.csv`、各域谱统计和逐查询数据 |

## 环境与数据

建议在 Linux 上使用 Python 3.10。表 1 的依赖版本取自检索复现环境。表 2 另需支持 vLLM 的 NVIDIA GPU，并使用仓库内的 SR-Agents 源码进行可编辑安装。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/download_data.py --verify-only
```

| 数据 | 固定版本 | 本地输入 |
|---|---|---|
| [SRA-Bench](https://huggingface.co/datasets/WeihangSu/SRA-Bench) | `6143f2634eb284955ce312213bac24b582d039f3` | `sra-bench/{corpus,instances}`，26,262 个技能、5,400 条查询、6 域 |
| [SkillRet](https://huggingface.co/datasets/ThakiCloud/SKILLRET) | `a050ad233a504a43135bafe8cdf45574052b5729` | `skillret/{skills,queries,qrels}/test.jsonl`，6,006 个技能、4,392 条查询、7,187 条相关性标注 |
| [ToolQA 外部语料](https://drive.google.com/file/d/1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk/view) | `toolqa.sha256` 记录所需的 12 个文件 | `external/SR-Agents/data/external/toolqa/external_corpus/`，供表 2 的 ToolQA 工具读取 |

两个下载脚本都以 SkillCROP 仓库根目录为基准，自动建目录并校验 SHA-256。上面的 `download_data.py` 下载表 1 的两套输入；仅运行表 2 时可用 `python scripts/download_data.py --dataset sra-bench`，再按下节命令下载 ToolQA 外部语料。下载目录已列入 `.gitignore`。

手动下载时按以下布局放置文件。SRA-Bench 保留上游的 `corpus/` 和 `instances/`。SkillRet 将上游 `data/` **里面**的三个子目录直接放入 `skillret/`。ToolQA 解压后将包含 `agenda/`、`dblp/`、`flights/` 等目录的那一层放在 `external_corpus/`。可在仓库根目录分别运行 `sha256sum -c data.sha256` 和 `sha256sum -c toolqa.sha256` 校验文件内容和路径。

```text
SkillCROP/
├── sra-bench/
│   ├── corpus/corpus.json
│   └── instances/                # 六个任务域的 JSON
├── skillret/
│   ├── skills/test.jsonl
│   ├── queries/test.jsonl
│   └── qrels/test.jsonl
└── external/SR-Agents/data/external/toolqa/external_corpus/
    ├── agenda/agenda_descriptions_merged.jsonl
    └── …                         # 其余文件见 toolqa.sha256
```

## 表 1　主检索实验

```bash
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
bash scripts/run_retrieval.sh
```

脚本使用 split seed 42、五个拟合种子、11 种方法和全技能候选池。两套数据分别产生 270/5,130 和 219/4,173 条校准/测试查询。沿用历史复现表中的 CSLS 变体 `csls_adapted`。完整的跨视图 CSLS 也保留在 Python 入口。原有复现结果与论文报告值有差异，生成的表格应标为复现结果。

可以先只运行数据准备，输出目录单独指定。

```bash
python reproduction/run_sra_bench.py --data-root sra-bench --run-dir results/prepare/sra --calibration-ratio 0.05 --stage prepare
python reproduction/run_skillret.py --data-root skillret --run-dir results/prepare/skillret --calibration-ratio 0.05 --stage prepare
```

## 表 2　全量智能体评测

```bash
python -m pip install -r requirements.txt 'vllm==0.11.0' 'openai==2.1.0' gdown -e ./external/SR-Agents
python scripts/download_toolqa.py
sha256sum -c toolqa.sha256
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
hf download meta-llama/Llama-3.1-8B-Instruct --local-dir models/Llama-3.1-8B-Instruct
hf download sentence-transformers/all-mpnet-base-v2
```

Llama 权重需要已获该模型访问权限的 Hugging Face 账号。最后一条下载命令将 ToolQA 文本检索模型放入 Hugging Face 缓存。下面先按历史 E2E 配置构建检索索引，再评测。已为诊断导出过两套 Qwen 向量时可跳过共享的导出步骤。

```bash
bash scripts/export_paper_embeddings.sh
python -m e2e_eval.pipeline freeze-split --config e2e_config.yaml
python -m e2e_eval.pipeline build-retrieval --config e2e_config.yaml
python scripts/calib_to_official.py
bash scripts/serve_local_models.sh start
bash scripts/run_official_pipeline.sh all
python scripts/table2.py
```

历史端到端配置用 50% 的查询拟合居中投影（K=6、R=2），向全部任务注入检索到的前 3 个技能。四个对照为 Direct、Oracle、BM25 候选 50 选 1、BM25 候选 50 渐进披露。两台模型服务默认占用 GPU 0 和 1，监听端口 8001 和 8002。单 GPU 可依次执行 `start qwen`、`run_official_pipeline.sh qwen`、`stop qwen`，再用 `LLAMA_GPU=0` 启动 Llama 并运行其评测。汇总命令生成 `results/table2.csv`，按实际评分总数计算微平均成功率，按全部完成推理的记录计算平均延时和 token（含答错的记录）。成本字段有缺失时会留空，并列出有效记录数。表 2 应核对 60 个模型 × 方法 × 域的评分文件、实际样本数与完成推理数。历史 ToolQA 评分与论文有差异，论文最终逐任务结果仍待核对。

仓库中的 `external/SR-Agents/` 基于 [SR-Agents](https://github.com/oneal2000/SR-Agents/tree/277fd8d2bbd7d3b81a5cf4ffa6e87e18c7906e4f)，保留原许可证和本地实验使用的调用计时、token 记录与 BigCodeBench 评分进程修改。发布目录适配了 SRA-Bench 和 ToolQA 的本地数据路径。`reproduction/run_sra_e2e_1to9*.sh` 是可选留出集实验，默认只评测 4,860 条查询，可复用表 1 的原始编码并重新划分、拟合。完成上面的表 1 后，可用以下命令先生成任务计划，再运行该变体。

```bash
hf download sentence-transformers/all-mpnet-base-v2 --local-dir models/all-mpnet-base-v2
bash reproduction/run_sra_e2e_1to9_toolqa_cached.sh --run-dir results/heldout --prepare-only
bash reproduction/run_sra_e2e_1to9_toolqa_cached.sh --run-dir results/heldout --resume
```

## 表 3–6 与图 2

```bash
hf download Qwen/Qwen3-Reranker-0.6B --local-dir models/Qwen3-Reranker-0.6B
hf download BAAI/bge-base-en-v1.5 --local-dir models/bge-base-en-v1.5
# 首次运行先下载上文的 Qwen3-Embedding-0.6B，并导出诊断所用的向量
bash scripts/export_paper_embeddings.sh
bash scripts/run_diagnostics.sh
```

`splits/` 中随附的是历史 60/20/20 诊断划分。表 3–6 的脚本保留了该协议，具体数值与最终论文表格的逐项对应仍待核实。图 2 单独运行的命令如下，运行目录同为仓库根目录。

```bash
for dataset in sra skillret; do
    python scripts/mechanism_v2_corruption.py --dataset "$dataset"
    python scripts/mechanism_v2_spectrum.py --dataset "$dataset" --n-perm 1000
done
python scripts/mechanism_v2_report.py --dataset all
```

`e1_matched_rank*.py`、`e1b_hybrid*.py` 是额外的固定秩与混合秩预算实验。`baselines/`、`calibration_pipeline.py` 和两个 `export_*embeddings.py` 提供独立使用的基线、校准及向量导出实现。
