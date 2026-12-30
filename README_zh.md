<div align="center">

# NanoLoop (`Read_XSA`)

**基于纯凸跨循环 Read 门控与排他自注意力（XSA）的权重共享循环 Transformer**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.9.1](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C.svg)](https://pytorch.org/)
[![Based on nanochat](https://img.shields.io/badge/Built%20on-karpathy%2Fnanochat-black.svg)](https://github.com/karpathy/nanochat)
[![Release v1.0.0](https://img.shields.io/badge/Weights-v1.0.0-0D9488.svg)](https://github.com/vacamangadass-gif/nanoloop/releases/tag/v1.0.0)

[English](README.md) · [简体中文](README_zh.md) · [架构设计](docs/ARCHITECTURE.md) · [实验报告（27 次消融 + 12B 训练）](docs/EXPERIMENTS.md) · [模型卡片](MODEL_CARD.md)

</div>

---

NanoLoop 是基于 [karpathy/nanochat](https://github.com/karpathy/nanochat) 构建的开源研究与生产训练代码库，探索如何通过**中间层权重共享循环**（`P + L×2 + C`）在减少 **29%–36% 参数量**的情况下逼近完整深度 Transformer 的表示能力，并将其从受控消融扩展至 **4.1943 亿（419.43M）参数、12B Token 训练量的 GPT-2 级模型（`gpt2_loop_d1024`）**。

历经 **27 次受控单卡消融实验**（`d = 384 → 512`，`seq = 512 → 2048`）以及 **12B Token 生产级预训练与对话微调**（`12 → 20` 逻辑层，`d = 1024`），我们的最优方案 **`Read_XSA`** 结合了三项核心设计：
1. **共享第二遍值嵌入（`ve_mode = "shared"`）**——以 `+0` 额外参数在 Pass 2 复用 Token 级 Value Embeddings，使 Pass 2 的迭代精修幅度翻倍（Logit Lens $\Delta\text{bpb}$ 提升 `2.05×`）。
2. **纯凸范数匹配跨循环 Read 门控（`read_mode = "convex"`）**——在 Pass 2 入口对 RMS 归一化后的 Pass 1 采样状态（`[h_pre, h_mid, h_p1]`）进行纯凸 Softmax 路由（仅 `+d + 3` 参数）；所有随机种子均自发将中段采样 `h_mid` 剪枝归零，收敛为 `[0.389, 0, 0.611]` 的双节点边界跨层高速通道。
3. **零拷贝 GQA 排他自注意力（`XSA`）**——在最后四个逻辑层将注意力输出正交投影到单位化 Value 向量正交补空间（`+0` 参数），将跨文档注意力泄漏降低约 `30%`，并将 Read 的内容路由敏感度放大 `2.74×`。

<p align="center">
  <img src="assets/figures/architecture_read_xsa.png" alt="NanoLoop Read_XSA 架构图" width="98%">
</p>

<p align="center">
  <img src="assets/figures/prod_gpt2_loop_d1024_curves.png" alt="gpt2_loop_d1024 12B 生产训练曲线" width="98%">
</p>

---

## 核心实验结果

### 生产模型 `gpt2_loop_d1024`（`12 → 20` 逻辑层，`419.43M` 参数，`12B` Tokens）

在单卡 `NVIDIA A100-SXM4-40GB`（`BF16`）上使用 ClimbMix-400B（`V = 32,768`, `seq = 2,048`）完成 `11.9999B` Token 预训练，随后进行 Chat SFT 对话微调（`SmolTalk` + `MMLU ×3` + `GSM8K ×4`）：

| 阶段 | 配置 / 训练规模 | 总参数量（对比稠密 20 层） | 最终 `val_bpb` | `CORE`（22 项任务） | MFU | 训练 / 挂钟耗时 |
|---|---|---|---:|---:|---:|---:|
| **基座预训练（Base）** | `2 + 8×2 + 2`, `d = 1024`, `12.00B` tok（`22,888` 步） | `419.43M`（较 `654.31M` **`-35.9%`**） | **`0.745026`** | **`0.244235`** *（达 GPT-2 124M `0.2565` 的 `95.2%`）* | 末步 `56.28%` *（均值 `59.23%`）* | `40.02 h` / `43.89 h` |
| **对话微调（Chat SFT）** | `SmolTalk + MMLU + GSM8K`（`step 934`） | `419.43M`（`loop_params = 1,027`） | **`0.299034`** | — | — | — |

> **说明**：`meta_000934.json` 记录了 SFT 最终 `val_bpb = 0.299034`；检查点元数据中未持久化 `ChatCORE` 与采样输出。下载权重后可通过 `python -m scripts.chat_eval -i sft -g gpt2_loop_d1024` 在本地复现评测。

### 27 次受控消融与 3 种子扩展实验亮点（`A100-40GB`，ClimbMix `V = 8192`）

- **`d = 512, seq = 2048, 600M` Token 3 种子稳健恢复（`seeds = [42, 137, 3407]`）**：
  - **`Read_XSA`**（`50.33M` 参数，较 `71.30M` 的 `D12` 少 `29.4%`）在文档隔离评测中恢复了 `D8 → D12` 深度差距的 **`62.44%`（`val_bpb = 1.006222 ± 0.000442`）** 和 **`63.78%`（`heldout_bpb = 0.972033 ± 0.000750`）**，在 **全部 3 个种子 × 4 项指标上均全面超越朴素循环 `L2`**，同时比 `D12` 快 **`143.9s`（`-6.3%`）**。
  - 在常规未掩码 `seq = 2048` 评测（`*_flat`）上，**`Read_XSA` 达到 `D12` 性能的 `93.93%`（`val_flat = 1.023843`）与 `96.40%`（`heldout_flat = 0.990483`）**（在 `seed=137` 上甚至直接超越 `D12`），将跨文档注意力泄漏相比 `D12` 和 `D8more` 分别降低 **`30.7%`** 和 **`29.9%`**。
- **与等计算量基线 `D8more`（`872.7M` Token，多训练 `+45.5%` 数据）对比**：`Read_XSA` 在文档隔离 `heldout_bpb` 上与 `D8more` 统计持平（`0.972033` vs `0.971980`），少用 **`31.3%`** 训练 Token 且挂钟时间快 **`133.1s`（`-5.9%`）**，并在 **3/3 种子的常规 flat 评测上全面击败 `D8more`**（`-0.007211 val_flat`, `-0.007344 heldout_flat`）。
- **正向扩展趋势与机制因果证明**：从 `(d=384, seq=512)` 扩展至 `(d=512, seq=2048)` 时，`Read_XSA` 的文档隔离恢复率跃升 `+8.0 / +9.2 pp`，对 `D8more` 的 flat 优势扩大 `5.2×–14.0×`。Logit Lens 诊断表明 Pass 2 将 **`17.53%`** 的错误预测修正为正确（仅 `3.17%` 改错，**净修正比 `5.53×`**，`Δbpb = -0.3348`）；因果干预在 3/3 种子上呈严格单调退化（`normal < shuffle [+0.0110] < static [+0.0450] < off [+0.0743]`）。

完整逐种子数据、配对差值统计与 Phase 0–3 可视化图表见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) 及 [`results/summary_metrics.json`](results/summary_metrics.json)。

---

## 快速开始

### 1. 环境安装（`uv`）

```bash
git clone https://github.com/vacamangadass-gif/nanoloop.git
cd nanoloop

# 按需选择 CUDA GPU 或 CPU/MPS 环境
uv sync --extra gpu --group dev   # CUDA 12.8 (A100/H100/RTX)
# uv sync --extra cpu --group dev # 纯 CPU / Apple Silicon
source .venv/bin/activate
```

### 2. 下载发布权重 `gpt2_loop_d1024` 并通过 CLI 对话

[`scripts/download_weights.py`](scripts/download_weights.py) 可从 GitHub Releases 自动下载分词器及 Base / SFT 权重至 `$NANOCHAT_BASE_DIR`（默认 `~/.cache/nanochat`）并校验 SHA256：

```bash
# 仅预览下载计划（不发起网络请求）
python -m scripts.download_weights --dry-run

# 下载 Chat SFT 权重与分词器（或使用 --variant all / --variant base）
python -m scripts.download_weights --variant sft

# 交互式对话（或使用 -p 单轮提问）
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024 -p "Explain why the sky is blue."
```

### 3. 训练、评测与 Colab Notebook

- **复现 `12B` 生产预训练与 SFT**（[`scripts/base_train.py`](scripts/base_train.py), [`scripts/chat_sft.py`](scripts/chat_sft.py)）：
  ```bash
  python -m nanochat.dataset -n 280 -w 8
  python -m scripts.tok_train
  python -m scripts.base_train \
    --loop-preset gpt2_loop_d1024 --window-pattern L \
    --target-tokens 12000000000 --total-batch-size 524288 \
    --device-batch-size 8 --auto-resume --model-tag gpt2_loop_d1024
  python -m scripts.chat_sft --model-tag gpt2_loop_d1024 --device-batch-size 8
  ```
- **Google Colab Notebooks**：
  - [`notebooks/gpt2_loop_prod.ipynb`](notebooks/gpt2_loop_prod.ipynb)——支持断点续训的 `12B` 生产预训练与 SFT 启动器（自动适配 H100 FP8 与 A100 BF16 并同步至 Google Drive）。
  - [`notebooks/nanochat_loop_A100_v2.ipynb`](notebooks/nanochat_loop_A100_v2.ipynb)——Phase 0–3 独立子进程受控消融实验启动器。

### 4. 运行 CPU 单元与流水线测试

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" pytest -v \
  tests/test_loop_gpt.py tests/test_loop_pipeline.py \
  tests/test_gpt2_loop_prod.py tests/test_download_weights.py
```

---

## 有效经验 vs. 无效/冗余设计总结

| 机制 / 设计决策 | 结论 | 定量实验依据 |
|---|---|---|
| **中间层权重共享循环（`2 + L×2 + 2`）** | **有效** | 以少 `29.4%` 的参数量在 `d=512` 恢复 `47.0%–47.6%` 深度差距；`12 → 20L` 将参数从 `654.3M` 降至 `419.4M`（`-35.9%`）。 |
| **共享 Pass 2 值嵌入（`ve_mode="shared"`）** | **有效** | 零新增参数；移除 Pass 2 VE（`VE_ctrl`）导致 `val_bpb` 恶化 `+0.002259`，并使 Pass 2 Logit Lens 精修幅度减半（`-0.1943 → -0.0946`）。 |
| **纯凸范数匹配 Read（`read_mode="convex"`）** | **有效** | 仅 `+d + 3` 参数；消除了 `tanh` 鞍点与跨层尺度失配；3/3 种子因果干预严格单调（`d=512` 关闭 Read 损失 `+0.0743` BPB）。 |
| **零拷贝 GQA `XSA`（末 4 个逻辑层）** | **有效** | `+0` 参数；与 `Read` 产生 `110.5%` 超线性协同效应，Read 乱序敏感度提升 `2.74×`，跨文档泄漏降低约 `30%`。 |
| **按真实训练 Token 数缩放 Muon 权重衰减** | **有效** | 依据真实 `--target-tokens`（而非 `12 * scaling_params`）缩放权重衰减（`12B` 时 `0.28 → 0.03083`），避免长训过衰减。 |
| **延迟启用循环（`delayed_loop=True`）** | **无效（已弃用）** | 仅节省 `-4.5%` 挂钟时间，却损失了 `L2` 增益的 `71.5%`；共享权重必须从第 0 步起协同适应 Pass 1 与 Pass 2。 |
| **逐层 Norm 缩放增益（`loop_norm_gains=True`）** | **无效（已弃用）** | 额外缩放参数与无参 RMSNorm、$\text{ReLU}^2$ 及 Muon `wd = 0.10` 冲突，导致 `mean_delta_p` 坍塌（`0.0513`）。 |
| **Pass 2 MLP LoRA（`Read_XSA_LoRA_v2`）** | **非必要** | 修复转置 `fan_in`、$r^{-1/2}$ 缩放及学习率后虽恢复 `-0.00933 BPB`，但更精简的 `Read_XSA` 仍在全部 4 项 BPB 与速度上胜出，且额外参数少 `128×`。 |

---

## 仓库目录结构

```text
.
├── README.md                              # 英文主文档与快速开始
├── README_zh.md                           # 简体中文镜像文档
├── MODEL_CARD.md                          # gpt2_loop_d1024 模型卡片与 SHA256 校验表
├── LICENSE                                # MIT 开源协议
├── pyproject.toml                         # uv / Python 3.10+ 项目依赖配置
├── docs/
│   ├── ARCHITECTURE.md                    # 数学推导、调度表、Read_XSA 与优化器细节
│   └── EXPERIMENTS.md                     # 27 次 Phase 0-3 消融报告与 12B 生产训练结果
├── assets/figures/                        # 300-DPI 实验与架构图表
│   ├── architecture_read_xsa.png
│   ├── prod_gpt2_loop_d1024_curves.png
│   ├── ablation_and_scaling.png
│   └── mechanistic_diagnostics.png
├── results/                               # 脱敏后的生产与消融 JSON/JSONL 指标数据
│   ├── summary_metrics.json
│   ├── gpt2_loop_d1024_metrics_history.jsonl
│   ├── gpt2_loop_d1024_base_meta.json
│   └── gpt2_loop_d1024_sft_meta.json
├── nanochat/                              # 核心 GPT、Read_XSA、MuonAdamW、推理引擎与配置
│   ├── gpt.py
│   ├── loop_configs.py
│   ├── engine.py
│   ├── optim.py
│   └── ...
├── scripts/                               # 训练、评测、绘图与权重下载 CLI 脚本
│   ├── download_weights.py
│   ├── plot_results.py
│   ├── base_train.py / base_eval.py
│   ├── chat_sft.py / chat_eval.py / chat_cli.py
│   └── loop_prep.py / loop_calibrate.py / loop_train.py / loop_colab.py
├── notebooks/                             # 支持断点续训的 Google Colab 启动脚本
│   ├── gpt2_loop_prod.ipynb
│   └── nanochat_loop_A100_v2.ipynb
├── tasks/                                 # SFT 与 ChatCORE 任务集（SmolTalk, MMLU, GSM8K, ARC, HumanEval）
├── runs/                                  # 参考训练 Shell 脚本
└── tests/                                 # CPU 单元与流水线回归测试套件
```

---

## 开源协议与致谢

- 本项目基于 [MIT License](LICENSE) 开源（`Copyright (c) 2025 Andrej Karpathy`, `Copyright (c) 2026 NanoLoop Contributors`）。
- 致谢 [**karpathy/nanochat**](https://github.com/karpathy/nanochat)——NanoLoop 的 Transformer 主干、`MuonAdamW` 优化器、RustBPE 分词器、`CORE`/`ChatCORE` 评测套件及 `KVCache` 推理引擎均构建于其之上。

## 引用

```bibtex
@misc{nanoloop2026,
  title  = {NanoLoop: Weight-Tied Recurrent Transformers with Pure-Convex Cross-Loop Read and Exclusive Self-Attention},
  author = {NanoLoop Contributors},
  year   = {2026},
  url    = {https://github.com/vacamangadass-gif/nanoloop}
}
```
