# Budgeted Civil Inquiry · 预算约束下的民事庭审发问

[简体中文](#中文) · [English](#english)

## 中文

FMOC-AWR 研究中国民事庭审中的一个问题：**发问次数有限时，应该优先澄清哪些事实，以及这些事实如何帮助检索相关法条？**

| 阶段 | 核心工作 | 入口 |
| --- | --- | --- |
| R001 · 法条检索 | 将法律规范切分到条，并用 BM25 与 BGE-M3 构建混合检索索引。 | [法条处理](experiments/src/build_k_norm.py) · [索引 Notebook](experiments/notebooks/01_build_k_norm_index.ipynb) |
| R002 · 50 案试点 | 核对事实来源，构建庭前可见输入和固定的法条检索结果，运行零发问基线。 | [试点构建与评估](experiments/src/pilot_dataset/) |
| R003 · 质量审计 | 检查提问改写的一致性、同义事实去重、模拟回答的范围与证据支撑，并生成法律专家复核清单。 | [审计与复核](experiments/src/audit_r003/) |

目前处于试点阶段，R003 仍待专家复核。公开仓库提供实验代码、配置、索引 Notebook 和测试。案件材料、逐案审核产物、生成索引和 API 密钥均在本地管理。

在仓库根目录运行以下命令，即可安装依赖并运行本地测试。依赖本地数据或实验产物的测试会在输入缺失时跳过。

```sh
python -m pip install -r experiments/requirements-data.txt
python -m pytest -q experiments/tests
```

各阶段的入口、所需输入及 API 配置见[实验指南](experiments/README.md#中文)。

## English

FMOC-AWR studies a question in Chinese civil trials: **When the number of questions is limited, which facts should be clarified first, and how can those facts guide retrieval of relevant legal provisions?**

| Stage | Core work | Entry point |
| --- | --- | --- |
| R001 · Legal provision retrieval | Split legal texts into individual provisions and build a hybrid BM25 and BGE-M3 index. | [Corpus builder](experiments/src/build_k_norm.py) · [Indexing notebook](experiments/notebooks/01_build_k_norm_index.ipynb) |
| R002 · 50-case pilot | Verify where facts come from, construct pretrial inputs and fixed retrieval results, and run a zero-question baseline. | [Pilot construction and evaluation](experiments/src/pilot_dataset/) |
| R003 · Quality audit | Check consistency across question phrasings, deduplication of equivalent facts, and the scope and grounding of simulated answers. Generate a worklist for legal expert review. | [Audit and review](experiments/src/audit_r003/) |

The project is at the pilot stage, and R003 is pending expert review. The public repository includes experiment code, configurations, the indexing notebook, and tests. Case materials, case-level audit outputs, generated indices, and API keys are managed locally.

Run these commands from the repository root to install dependencies and run the local tests. Tests that depend on local data or run artifacts skip when their inputs are missing.

```sh
python -m pip install -r experiments/requirements-data.txt
python -m pytest -q experiments/tests
```

See the [experiment guide](experiments/README.md#english) for entry points, required inputs, and API setup.
