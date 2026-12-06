# GPU 实验目录（VS Code + Google Colab Pro）

本目录用于存放面向法律主动提问与检问协同研究（C1 / C3 / C7 / C8）的 GPU 实验代码、Notebook 入口与配置。

## 目录结构

- `notebooks/`：VS Code 直连 Google Colab 运行的 `.ipynb` 入口文件
  - `00_colab_env_check.ipynb`：Colab GPU 环境检查 + Google Drive 持久化目录初始化模板
- `src/`：可复用的 Python 模块（数据加载、检索器、模拟器、评测指标、训练脚本）
- `configs/`：实验超参数、模型列表与案由配置（YAML / JSON）
- `data/`：本地管理的原始语料、清洗数据和索引输入
- `outputs/`：本地管理的评测结果、运行日志和检查点

## C1 商用 API 设置

[commercial_api.json](configs/commercial_api.json) 集中设置后续实验所用的服务商与模型。

| 实验角色 | 配置角色 | 模型 | 环境变量 |
| --- | --- | --- | --- |
| 原告模拟器 | `simulator_plaintiff` | DeepSeek `deepseek-flash` | `DEEPSEEK_API_KEY` |
| 被告模拟器 | `simulator_defendant` | DeepSeek `deepseek-flash` | `DEEPSEEK_API_KEY` |
| 跨家族模拟器 | `simulator_heldout` | Qwen `qwen3.8-flash` | `DASHSCOPE_API_KEY` |
| 事实抽取 | `extractor` | MiniMax `MiniMax-M4` | `MINIMAX_API_KEY` |
| 自动评测 Judge | `judge` | MiniMax `MiniMax-M4` | `MINIMAX_API_KEY` |

DeepSeek 和 Qwen 模拟器发送 `temperature=0` 并关闭思考模式。截至 2026-12-05，DeepSeek 官方的 `deepseek-flash` 指向 DeepSeek-V4.1-Flash-1017。跑批时记录服务端模型标识与 `usage`。Qwen 默认使用百炼华北 2（北京）的地址。若密钥在新加坡创建，将 `DASHSCOPE_BASE_URL` 设置为 `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`。使用工作空间专属地址时，将该变量设置为密钥所属工作空间的 `/compatible-mode/v1` 地址。

已冻结的 M0 审核清单引用 [commercial_api.m0-frozen.json](configs/commercial_api.m0-frozen.json) 中的原始配置。用 Flash 重新审核时，通过 `--out-dir` 指定一个新的批次目录，从 `triage` 阶段开始。

MiniMax 使用 `medium` 思考档位，客户端只返回 `content`，默认生成上限为 4096 token。其 API 采用服务端温度设置。大陆站密钥使用默认地址，国际站密钥通过 `MINIMAX_BASE_URL=https://api.minimax.io/v1` 切换地址。

在项目根目录执行以下命令。第一条检查当前进程能否读取密钥。带 `--live` 的命令会发送一次可计费的合成提示。DeepSeek 和 Qwen 的测试生成上限为 16 token，MiniMax 的测试生成上限为 1024 token。

```powershell
python -m experiments.src.commercial_api
python -m experiments.src.commercial_api --live simulator_plaintiff
python -m experiments.src.commercial_api --live judge
```

Windows 上的 Qwen 和 MiniMax 优先读取环境变量，也可以读取当前 Windows 用户加密保存的本地密钥。轮换密钥后，在项目根目录运行对应的 PowerShell 命令即可更新加密凭据。

```powershell
New-Item -ItemType Directory -Force -Path 'experiments/.secrets' | Out-Null
Read-Host -AsSecureString '新的 Qwen API Key' | ConvertFrom-SecureString | Set-Content -Encoding ascii 'experiments/.secrets/dashscope_api_key.dpapi'
Read-Host -AsSecureString '新的 MiniMax API Key' | ConvertFrom-SecureString | Set-Content -Encoding ascii 'experiments/.secrets/minimax_api_key.dpapi'
```

在 Colab 中从包含 `experiments/` 的项目目录运行。Colab 网页端可从 Secrets 为当前 Notebook 授权对应密钥，然后在内核进程中加载。VS Code 内核如果无法读取 Colab Secrets，可改用 `from getpass import getpass` 并执行 `os.environ["DEEPSEEK_API_KEY"] = getpass("DEEPSEEK_API_KEY: ")`。使用其他角色时填对应变量名。

```python
import os
from google.colab import userdata
from experiments.src.commercial_api import CommercialAPI

os.environ["DEEPSEEK_API_KEY"] = userdata.get("DEEPSEEK_API_KEY")
api = CommercialAPI()
# 显式连通性测试，取消下一行的注释后会发起一次请求。
# result = api.complete("simulator_plaintiff", [{"role": "user", "content": "请仅回复 OK。"}], max_output_tokens=16)
```

`complete()` 返回文本、角色、请求与响应的模型标识及 token 用量。接口报错或输出截断时抛出 `CommercialAPIError`，方便调用方按实验批次决定是否重试。真实案例入批前应按项目规则脱敏，Judge 的输入由后续裁判墙构建。

## Colab Pro 推荐工作流

1. **在 VS Code 中打开仓库根目录**，打开 `experiments/notebooks/` 下的对应 `.ipynb`。
2. **按阶段选卡**（右上角 `Select Kernel` → `Colab` → `New Colab Server`）：
   - 写代码 / 跑纯 API：本地或 Colab CPU
   - 向量建库 / 流程冒烟：`T4 (15 GB)`
   - 7B–8B 推理评测与 Pilot：`L4 (24 GB)`（支持 `bf16` + FlashAttention-2，性价比最高）
   - 7B–8B 正式训练（LoRA-SFT / DPO / 离线 DAG-GRPO）：`A100 (40/80 GB)`
3. **持久化目录约定**：挂载 Google Drive 后，大文件统一写入 `/content/drive/MyDrive/legal_research/`：
   - `data/`：原始与清洗后的裁判文书/案件集
   - `indices/`：法条、类案、书证向量检索索引
   - `checkpoints/`：LoRA 权重与训练断点
   - `outputs/`：完整多轮交互轨迹与评测日志
4. **防闲置扣费**：跑完长实验后及时断开并删除 Colab Server，或在最后一个单元格启用 `runtime.unassign()`。
