#!/bin/bash

# 本脚本用于训练你自己的 GPT-2 级 LLM（预训练 + 微调）
# 设计为在一台全新的 8XH100 GPU 节点上运行，大约需要 1.5 小时完成。

# 1) 最简单的启动方式：
# bash runs/speedrun.sh
# 2) 在 screen 会话里启动（因为运行大约需要 1.5 小时）：
# screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh
# 3) 带 wandb 日志启动，但需要先配置好 wandb（见下文）：
# WANDB_RUN=speedrun screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh

# 默认的中间产物目录在 ~/.cache/nanochat
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# 用 uv 搭建 Python venv 环境

# 安装 uv（如果还没装的话）
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# 创建本地 .venv 虚拟环境（如果不存在）
[ -d ".venv" ] || uv venv
# 安装仓库依赖
uv sync --extra gpu
# 激活 venv，让 `python` 使用项目的 venv 而不是系统 python
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb 配置
# 如果你希望用 wandb 记录日志（它很好用！推荐）。
# 1) 先确保已登录 wandb，例如运行：
#    `wandb login`
# 2) 运行本脚本时设置 WANDB_RUN 环境变量，例如：
#    `WANDB_RUN=d26 bash speedrun.sh`
if [ -z "$WANDB_RUN" ]; then
    # 默认使用 "dummy"：它被当作特殊情况处理，跳过 wandb 日志
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Tokenizer（分词器）

# 下载预训练数据集的前 ~2B 字符
# 每个数据 shard 约 2.5 亿字符
# 所以此刻要下载 2e9 / 250e6 = 8 个数据 shard
# 每个 shard 约 100MB（压缩后）文本，所以磁盘上约 ~800MB 数据
# 数据是如何制备的，请看 dev/repackage_data_reference.py
python -m nanochat.dataset -n 8
# 立即在后台也启动下载更多 shard，与 tokenizer 训练并行
# GPT-2 级预训练大约需要 150 个 shard，多下 20 个留作余量。
# 整个数据集总共最多有 6542 个 shard。
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!
# 用 ~2B 字符的数据训练 tokenizer，词表大小 2**15 = 32768
python -m scripts.tok_train
# 评估 tokenizer（报告压缩率等）
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# 基础模型（预训练）
echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# d24 模型（轻微欠训以击败 GPT-2 => 把 data:params 比例从计算最优的 10.5（默认值）降到 8）
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=24 --target-param-data-ratio=8 --device-batch-size=16 --fp8 --run=$WANDB_RUN
# 评估模型：CORE 指标、train/val 上的 BPB，并采样
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval -- --device-batch-size=16

# -----------------------------------------------------------------------------
# SFT（教模型对话特殊 token、工具使用、多选题）

# 运行 SFT 并评估模型
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft

# 用 CLI 跟模型聊天！去掉 -p 参数即可交互式聊天
# python -m scripts.chat_cli -p "Why is the sky blue?"
