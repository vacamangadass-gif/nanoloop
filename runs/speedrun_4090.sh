#!/bin/bash
set -Eeuo pipefail

# =============================================================================
# RTX 4090 48GB 单卡全流程训练脚本
#
# 功能：自动续训 + SIGINT/SIGTERM 安全保存 + 时间戳日志 + Checkpoint 滚动保留 + WandB 自动续接
# =============================================================================
#
# 推荐启动：
#   LOG_FILE="runs/logs/speedrun_$(date +%Y%m%d_%H%M%S).log"
#   screen -L -Logfile "$LOG_FILE" -S speedrun bash runs/speedrun_4090.sh

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR" runs/logs

# -----------------------------------------------------------------------------
# 环境准备
# -----------------------------------------------------------------------------
if [ -d ".venv" ]; then
    source .venv/bin/activate
else
    echo "ERROR: .venv 不存在，请先执行 uv sync --extra gpu"
    exit 1
fi

# -----------------------------------------------------------------------------
# 可配置参数
# -----------------------------------------------------------------------------
WANDB_RUN="${WANDB_RUN:-speedrun_4090}"
DEPTH="${DEPTH:-24}"
MODEL_TAG="${MODEL_TAG:-d${DEPTH}}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-8}"
SAVE_EVERY="${SAVE_EVERY:-200}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-3}"
AUTO_RESUME="${AUTO_RESUME:-1}"

echo "==== CONFIG ===="
echo "WANDB=$WANDB_RUN DEPTH=$DEPTH BATCH=$DEVICE_BATCH_SIZE SAVE_EVERY=$SAVE_EVERY KEEP=$KEEP_CHECKPOINTS"

# -----------------------------------------------------------------------------
# 1. Tokenizer / 数据集制备
# -----------------------------------------------------------------------------
python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 170 &
DATASET_PID=$!

if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]; then
    echo "==== 训练 Tokenizer ===="
    python -m scripts.tok_train
    python -m scripts.tok_eval
else
    echo "==== Tokenizer 已就绪 ===="
fi

echo "等待数据集..."
wait "$DATASET_PID"

# -----------------------------------------------------------------------------
# 2. 自动查找最新完整 checkpoint
# -----------------------------------------------------------------------------
CKPT_DIR="$NANOCHAT_BASE_DIR/base_checkpoints/$MODEL_TAG"
LATEST_STEP=""

if [ "$AUTO_RESUME" = "1" ] && [ -d "$CKPT_DIR" ]; then
    for f in "$CKPT_DIR"/model_*.pt; do
        [ -e "$f" ] || continue
        s="${f##*model_}"; s="${s%.pt}"
        if [ -f "$CKPT_DIR/meta_${s}.json" ] && [ -f "$CKPT_DIR/optim_${s}_rank0.pt" ]; then
            n=$((10#$s))
            if [ -z "$LATEST_STEP" ] || [ "$n" -gt "$LATEST_STEP" ]; then LATEST_STEP="$n"; fi
        fi
    done
fi

RESUME_ARGS=()
if [ -n "$LATEST_STEP" ]; then
    echo "==== 发现 checkpoint step $LATEST_STEP，自动续训 ===="
    RESUME_ARGS+=(--resume-from-step="$LATEST_STEP")
else
    echo "==== 没有发现可恢复 checkpoint，从 step 0 开始 ===="
fi

# -----------------------------------------------------------------------------
# WandB Run ID
# 有 checkpoint 时续接原 Run；从 step 0 开始时创建新 Run
# -----------------------------------------------------------------------------
WANDB_ID_FILE="$NANOCHAT_BASE_DIR/wandb_${MODEL_TAG}.id"

if [ -n "$LATEST_STEP" ] && [ -f "$WANDB_ID_FILE" ]; then
    WANDB_RUN_ID="$(cat "$WANDB_ID_FILE")"
    echo "==== 续接 WandB Run: $WANDB_RUN_ID ===="
else
    WANDB_RUN_ID="$(python -c 'import wandb; print(wandb.util.generate_id())')"
    echo "$WANDB_RUN_ID" > "$WANDB_ID_FILE"
    echo "==== 创建新 WandB Run: $WANDB_RUN_ID ===="
fi

export WANDB_RUN_ID

# -----------------------------------------------------------------------------
# 3. 基座模型预训练 (Base Model Pretraining)
# -----------------------------------------------------------------------------
echo "==== 基座预训练 ===="
python -m scripts.base_train_4090 \
    --depth="$DEPTH" \
    --target-param-data-ratio=8 \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --save-every="$SAVE_EVERY" \
    --keep-checkpoints="$KEEP_CHECKPOINTS" \
    --model-tag="$MODEL_TAG" \
    --run="$WANDB_RUN" \
    "${RESUME_ARGS[@]}"

# -----------------------------------------------------------------------------
# 4. 评估与微调（训练正常完成才会到这里）
# -----------------------------------------------------------------------------
echo "==== 评估基座模型 ===="
python -m scripts.base_eval --model-tag="$MODEL_TAG" --device-batch-size="$DEVICE_BATCH_SIZE"

echo "==== SFT 微调 ===="
python -m scripts.chat_sft --model-tag="$MODEL_TAG" --run="$WANDB_RUN"

echo "==== 评估 SFT ===="
python -m scripts.chat_eval -i sft --model-tag="$MODEL_TAG"

echo "==== 全部完毕 ===="
