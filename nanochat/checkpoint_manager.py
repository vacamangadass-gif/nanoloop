"""
保存和加载模型/优化器/状态检查点的工具。
"""
import os
import re
import json
import logging
import torch

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from nanochat.common import setup_default_logging

# 设置日志
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def _patch_missing_config_keys(model_config_kwargs):
    """为旧检查点中缺失的新配置键添加默认值。"""
    # 旧模型使用完整上下文训练（没有滑动窗口）
    if "window_pattern" not in model_config_kwargs:
        model_config_kwargs["window_pattern"] = "L"
        log0(f"Patching missing window_pattern in model config to 'L'")

def _patch_missing_keys(model_data, model_config):
    """为旧检查点中可能缺失的新参数添加默认值。"""
    n_layer = model_config.n_layer
    # resid_lambdas 默认为 1.0（恒等缩放）
    if "resid_lambdas" not in model_data:
        model_data["resid_lambdas"] = torch.ones(n_layer)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    # x0_lambdas 默认为 0.0（禁用）
    if "x0_lambdas" not in model_data:
        model_data["x0_lambdas"] = torch.zeros(n_layer)
        log0(f"Patching missing x0_lambdas in model data to 0.0")

def _atomic_torch_save(obj, path):
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_save(obj, path):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def prune_checkpoints(checkpoint_dir, keep_last=3, rank=0):
    """
    只保留最近 keep_last 个完整 checkpoint。
    一个完整 checkpoint 包括：
      model_xxxxxx.pt
      meta_xxxxxx.json
      optim_xxxxxx_rank{rank}.pt
    """
    if not os.path.isdir(checkpoint_dir):
        return

    # 清理上次异常中断遗留的临时文件
    for filename in os.listdir(checkpoint_dir):
        if filename.endswith(".tmp"):
            tmp_path = os.path.join(checkpoint_dir, filename)
            try:
                os.remove(tmp_path)
                logger.info(f"Removed stale temporary checkpoint: {tmp_path}")
            except OSError as e:
                logger.warning(
                    f"Failed to remove temporary checkpoint {tmp_path}: {e}"
                )

    steps = []

    for filename in os.listdir(checkpoint_dir):
        m = re.fullmatch(r"model_(\d{6})\.pt", filename)
        if m is None:
            continue

        step = int(m.group(1))

        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        optim_path = os.path.join(
            checkpoint_dir,
            f"optim_{step:06d}_rank{rank}.pt"
        )

        if (
            os.path.isfile(model_path)
            and os.path.isfile(meta_path)
            and os.path.isfile(optim_path)
        ):
            steps.append(step)

    steps.sort()

    for step in steps[:-keep_last]:
        for path in [
            os.path.join(checkpoint_dir, f"model_{step:06d}.pt"),
            os.path.join(checkpoint_dir, f"meta_{step:06d}.json"),
            os.path.join(
                checkpoint_dir,
                f"optim_{step:06d}_rank{rank}.pt"
            ),
        ]:
            if os.path.exists(path):
                os.remove(path)

        logger.info(f"Removed old checkpoint at step {step}")


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # 保存模型状态参数 (原子写入)
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        _atomic_torch_save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # 把元数据字典保存为 json (原子写入)
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        _atomic_json_save(meta_data, meta_path)
        logger.info(f"Saved metadata to: {meta_path}")
    # 注意：优化器状态按 rank 分片，因此每个 rank 必须保存自己那份。
    if optimizer_data is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        _atomic_torch_save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")

def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    # 加载模型状态
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device)
    # 如果请求则加载优化器状态
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location=device)
    # 加载元数据
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase):
    """
    一堆重复性代码：从给定检查点构建模型。
    返回：
    - 基座模型 - 未编译、未包 DDP
    - 分词器
    - 基座模型训练时保存的元数据
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, step, device, load_optimizer=False)
    if device.type in {"cpu", "mps"}:
        # 为 CPU 推理把 bfloat16 张量转成 float
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack：修复 torch compile 的问题，它会给所有键加 _orig_mod 前缀。
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    model_config_kwargs = meta_data["model_config"]
    _patch_missing_config_keys(model_config_kwargs)
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    _patch_missing_keys(model_data, model_config)
    with torch.device("meta"):
        model = GPT(model_config)
    # 加载模型状态
    model.to_empty(device=device)
    model.init_weights() # 注意：这有点笨，但我们需要初始化旋转位置编码。TODO：修复模型重新初始化
    # 主要是因为模型的pt文件没有保持RoPE的数值，to_empty之后cos和sin是空的，不初始化的话会导致里面根本没有这两个张量
    model.load_state_dict(model_data, strict=True, assign=True)
    # 让模型处于正确的训练阶段/模式
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # 加载分词器
    tokenizer = get_tokenizer()
    # 健全性检查：模型与分词器的兼容性
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"], f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model config vocab size {model_config_kwargs['vocab_size']}"
    return model, tokenizer, meta_data


def find_largest_model(checkpoints_dir):
    # 尝试猜测模型标签：取可用的最大模型
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) 通常所有模型标签都是 d<number> 形式，先试这个：
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) 如果不行，取最近更新的模型：
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


def find_last_step(checkpoint_dir):
    """
    找到最新可加载的模型 checkpoint。

    模型加载至少要求：
      model_xxxxxx.pt
      meta_xxxxxx.json

    optimizer 文件不强制要求，因为 eval 只加载模型。
    """
    steps = []

    for filename in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"model_(\d+)\.pt", filename)
        if match is None:
            continue

        step = int(match.group(1))

        model_path = os.path.join(
            checkpoint_dir,
            f"model_{step:06d}.pt",
        )
        meta_path = os.path.join(
            checkpoint_dir,
            f"meta_{step:06d}.json",
        )

        if (
            os.path.isfile(model_path)
            and os.path.isfile(meta_path)
        ):
            steps.append(step)

    if not steps:
        raise FileNotFoundError(
            f"No complete checkpoints found in {checkpoint_dir}"
        )

    return max(steps)

# -----------------------------------------------------------------------------
# 考虑 nanochat 目录结构的便捷函数

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None):
    if model_tag is None:
        # 默认猜测模型标签为最大的模型
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # 默认猜测 step 为最后一步
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # 构建模型
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(checkpoint_dir, step, device, phase)
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

def load_optimizer_state(source, device, rank, model_tag=None, step=None):
    """只加载给定 rank 的优化器分片，不重新加载模型。"""
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir)
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
    if not os.path.exists(optimizer_path):
        log0(f"Optimizer checkpoint not found: {optimizer_path}")
        return None
    log0(f"Loading optimizer state from {optimizer_path}")
    optimizer_data = torch.load(optimizer_path, map_location=device)
    return optimizer_data
