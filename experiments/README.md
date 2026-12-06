# Experiment Guide · 实验指南

[简体中文](#中文) · [English](#english)

## 中文

在仓库根目录运行命令。安装依赖和运行测试的步骤见[项目首页](../README.md#中文)。

| 阶段 | 所需输入与运行方式 |
| --- | --- |
| R001 | 运行 `python -m experiments.src.build_k_norm` 生成 `experiments/data/processed/k_norm_provisions.jsonl`，然后在 Colab T4/L4 上运行[索引 Notebook](notebooks/01_build_k_norm_index.ipynb)。Notebook 会加载法条语料和检索代码，构建 BM25 与 BGE-M3 索引。 |
| R002 | 准备本地冻结的候选案件和 R001 索引。运行 `python -m experiments.src.pilot_dataset.build_r002_pilot50 --help` 查看输入及运行选项。只重跑零发问评估时，使用 `experiments.src.pilot_dataset.run_r002_blind_only`。 |
| R003 | 准备 R002 生成的 `pilot50_cases.jsonl`。运行 `python -m experiments.src.audit_r003.run_r003_audit --help` 查看离线检查及实时调用选项。实时审核完成后，用 `experiments.src.audit_r003.build_expert_review_worklist` 生成复核清单。 |

默认从 `experiments/data/` 读取本地语料，并将实验产物写入 `experiments/outputs/`。在 Colab 中准备法条语料时，按 Notebook 所示路径在本地会话或 Google Drive 提供文件。

### API 配置

模型角色由 [commercial_api.json](configs/commercial_api.json) 定义。[commercial_api.m0-frozen.json](configs/commercial_api.m0-frozen.json) 保留了早期 M0 审核批次的配置。重跑 R003 时，用 `--output-dir` 指定独立的批次目录。

在环境变量中设置所需密钥。在 Colab 中可以通过 Secrets 读入并设置对应的环境变量。Windows 下 Qwen 和 MiniMax 也支持读取当前用户用 DPAPI 加密的密钥文件，路径分别为 `experiments/.secrets/dashscope_api_key.dpapi` 和 `experiments/.secrets/minimax_api_key.dpapi`。

| 默认模型角色 | 密钥环境变量 | 可选地址环境变量 |
| --- | --- | --- |
| DeepSeek 原被告模拟器 | `DEEPSEEK_API_KEY` | — |
| Qwen 跨模型模拟器 | `DASHSCOPE_API_KEY` | `DASHSCOPE_BASE_URL` |
| MiniMax 事实抽取与评估 | `MINIMAX_API_KEY` | `MINIMAX_BASE_URL` |

运行 `python -m experiments.src.commercial_api` 检查当前环境能否读取密钥。加上 `--live simulator_plaintiff` 或 `--live judge` 会发起一次可能计费的合成提示请求。

## English

Run commands from the repository root. See the [project README](../README.md#english) for dependency installation and local tests.

| Stage | Inputs and entry points |
| --- | --- |
| R001 | Run `python -m experiments.src.build_k_norm` to generate `experiments/data/processed/k_norm_provisions.jsonl`. Then run the [indexing notebook](notebooks/01_build_k_norm_index.ipynb) on a Colab T4 or L4. The notebook loads the provision corpus and retrieval code to build BM25 and BGE-M3 indices. |
| R002 | Prepare the locally frozen case candidates and the R001 index. Run `python -m experiments.src.pilot_dataset.build_r002_pilot50 --help` for input and execution options. Use `experiments.src.pilot_dataset.run_r002_blind_only` to rerun the zero-question evaluation alone. |
| R003 | Prepare the `pilot50_cases.jsonl` file produced by R002. Run `python -m experiments.src.audit_r003.run_r003_audit --help` for offline and live options. After a live audit, use `experiments.src.audit_r003.build_expert_review_worklist` to generate the review worklist. |

By default, the scripts read local corpora from `experiments/data/` and write run artifacts to `experiments/outputs/`. For Colab, make the provisions file available in the session or Google Drive at a location listed in the notebook.

### API setup

[commercial_api.json](configs/commercial_api.json) defines the model roles. [commercial_api.m0-frozen.json](configs/commercial_api.m0-frozen.json) records the settings used for the earlier M0 audit batch. Use `--output-dir` to give a fresh R003 run its own directory.

Set the required credentials as environment variables. In Colab, you can read them from Secrets and set the corresponding environment variables. On Windows, Qwen and MiniMax can also read credentials encrypted for the current user with DPAPI from `experiments/.secrets/dashscope_api_key.dpapi` and `experiments/.secrets/minimax_api_key.dpapi`, respectively.

| Default model role | Key environment variable | Optional endpoint environment variable |
| --- | --- | --- |
| DeepSeek plaintiff and defendant simulators | `DEEPSEEK_API_KEY` | — |
| Qwen cross-model simulator | `DASHSCOPE_API_KEY` | `DASHSCOPE_BASE_URL` |
| MiniMax fact extraction and evaluation | `MINIMAX_API_KEY` | `MINIMAX_BASE_URL` |

Run `python -m experiments.src.commercial_api` to check whether the credentials are available. Adding `--live simulator_plaintiff` or `--live judge` sends a synthetic prompt that may incur a charge.
