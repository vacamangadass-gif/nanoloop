"""
训练模型。在项目根目录下运行方式如下：

python -m scripts.base_train

或者分布式运行：

torchrun --nproc_per_node=8 -m scripts.base_train

如果你只在 CPU/Macbook 上运行，你会想要训练一个极小规模的 LLM。示例：
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc
import re
import json
import time
import math
import signal
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.loop_configs import LOOP_PRESETS, build_loop_preset_config
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint, prune_checkpoints
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core
from scripts.loop_colab import atomic_sync_file, restore_dir_from_drive, sync_checkpoint_dir

B_REF = 2**19  # d12 reference batch size ~= 524,288 tokens


def find_resumable_step(ckpt_dir: str, rank: int = 0) -> int | None:
    """Return latest complete checkpoint step (model + meta + optim) in `ckpt_dir`, else None."""
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    steps = []
    for fname in os.listdir(ckpt_dir):
        m = re.fullmatch(r"model_(\d{6})\.pt", fname)
        if m is None:
            continue
        step = int(m.group(1))
        if (
            os.path.isfile(os.path.join(ckpt_dir, f"meta_{step:06d}.json"))
            and os.path.isfile(os.path.join(ckpt_dir, f"optim_{step:06d}_rank{rank}.pt"))
        ):
            steps.append(step)
    return max(steps) if steps else None


def resolve_auto_resume_step(
    checkpoint_dir: str,
    sync_dir: str | None = None,
    rank: int = 0,
) -> int | None:
    """
    Locate latest complete checkpoint across `checkpoint_dir` and optional `sync_dir`.
    If `sync_dir` holds a newer complete checkpoint (or longer `metrics_history.jsonl`),
    restore it into `checkpoint_dir` before returning the step to resume from.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    local_step = find_resumable_step(checkpoint_dir, rank=rank)
    sync_step = find_resumable_step(sync_dir, rank=rank) if sync_dir else None

    if sync_dir and os.path.isdir(sync_dir):
        if sync_step is not None and (local_step is None or sync_step > local_step):
            restore_dir_from_drive(sync_dir, checkpoint_dir)
        sync_hist = os.path.join(sync_dir, "metrics_history.jsonl")
        local_hist = os.path.join(checkpoint_dir, "metrics_history.jsonl")
        if os.path.isfile(sync_hist):
            if (not os.path.isfile(local_hist)) or os.path.getsize(sync_hist) > os.path.getsize(local_hist):
                atomic_sync_file(sync_hist, local_hist)

    return find_resumable_step(checkpoint_dir, rank=rank)


def compute_training_horizon(
    num_iterations_arg: int,
    target_tokens_arg: int,
    target_flops_arg: float,
    target_param_data_ratio_arg: float,
    total_batch_size: int,
    num_flops_per_token: float,
    num_scaling_params: int,
) -> tuple[int, int, str]:
    """
    Compute `(num_iterations, total_tokens, source)` with strict priority:
      1) --num-iterations
      2) --target-tokens
      3) --target-flops
      4) --target-param-data-ratio
    """
    if num_iterations_arg > 0:
        num_iterations = int(num_iterations_arg)
        source = "num_iterations"
    elif target_tokens_arg > 0:
        num_iterations = max(1, round(target_tokens_arg / total_batch_size))
        source = "target_tokens"
    elif target_flops_arg > 0:
        num_iterations = max(1, round(target_flops_arg / (num_flops_per_token * total_batch_size)))
        source = "target_flops"
    elif target_param_data_ratio_arg > 0:
        target_tok = int(target_param_data_ratio_arg * num_scaling_params)
        num_iterations = max(1, target_tok // total_batch_size)
        source = "target_param_data_ratio"
    else:
        raise ValueError("No training horizon specified")
    total_tokens = total_batch_size * num_iterations
    return num_iterations, total_tokens, source


def compute_scaled_weight_decay(
    base_weight_decay: float,
    total_batch_size: int,
    total_tokens: int,
    d_ref: float,
    b_ref: int = B_REF,
) -> float:
    """Scale Muon weight decay using actual `total_tokens` under the T_epoch framework."""
    return base_weight_decay * math.sqrt(total_batch_size / b_ref) * (d_ref / total_tokens)


def append_metrics_history(history_path: str, record: dict) -> None:
    """Append a single JSON record to `metrics_history.jsonl`."""
    os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain base model")
    # 日志记录
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    # 运行环境
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    # FP8 训练
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
    parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
    # 模型架构
    parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
    parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
    parser.add_argument("--loop-preset", type=str, default="", choices=[""] + sorted(LOOP_PRESETS.keys()), help="optional nanochat-loop production preset (e.g. 'gpt2_loop_d1024')")
    parser.add_argument("--use-flex-doc-mask", action="store_true", help="enable FlexAttention BOS document isolation mask during training (disabled automatically inside evaluate_core)")
    # 训练周期（按优先级仅使用其中一个）
    parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
    parser.add_argument("--target-tokens", type=int, default=-1, help="explicit total training token horizon (-1 = disable; overrides target-flops and target-param-data-ratio)")
    parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
    parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
    # 优化设置
    parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
    parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
    parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
    parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
    parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    parser.add_argument("--auto-resume", action="store_true", help="automatically resume from latest complete checkpoint in checkpoint_dir or --sync-dir")
    # 评测
    parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
    parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
    parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
    parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
    parser.add_argument("--keep-checkpoints", type=int, default=0, help="keep only last N complete checkpoints (0 = keep all)")
    parser.add_argument("--sync-dir", type=str, default="", help="optional mirror directory (e.g. Google Drive) synced atomically on save/eval/SIGINT")
    # 输出
    parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
    return parser


def main(argv: list[str] | None = None):
    print_banner()
    parser = build_parser()
    args = parser.parse_args(argv)
    user_config = vars(args).copy()  # 用于日志记录

    stop_requested = False
    stop_signal = None

    def handle_signal(signum, frame):
        nonlocal stop_requested, stop_signal
        if stop_requested:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        stop_requested = True
        stop_signal = signum

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # -------------------------------------------------------------------------
    # 计算环境初始化与 wandb 日志
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    master_process = ddp_rank == 0 # 主进程负责日志记录、保存检查点等
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
    if device_type == "cuda":
        gpu_device_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_device_name)
        print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float('inf')  # MFU 对 CPU/MPS 没有意义
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

    # wandb 日志初始化
    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

    # Flash Attention 状态
    from nanochat.flash_attention import USE_FA3
    using_fa3 = USE_FA3
    if using_fa3:
        print0("✓ Using Flash Attention 3: efficient, new and awesome.")
    else:
        print0("!" * 80)
        if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
            print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
        else:
            print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
        print0("WARNING: Training will be less efficient without FA3")
        if args.window_pattern != "L":
            print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
            print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
        print0("!" * 80)

    # -------------------------------------------------------------------------
    # 分词器用于评测，且我们需要词表大小来初始化模型
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)
    vocab_size = tokenizer.get_vocab_size()
    bos_token_id = tokenizer.get_bos_token_id()
    print0(f"Vocab size: {vocab_size:,} | BOS token id: {bos_token_id}")

    # -------------------------------------------------------------------------
    # 初始化模型
    def build_model_meta(depth: int, loop_preset: str = ""):
        """在 meta 设备上构建指定深度或循环预设的模型（仅包含形状/数据类型，无实际数据）。"""
        if loop_preset:
            config = build_loop_preset_config(
                preset=loop_preset,
                vocab_size=vocab_size,
                sequence_len=args.max_seq_len,
                window_pattern=args.window_pattern,
                bos_token_id=bos_token_id,
                use_flex_doc_mask=args.use_flex_doc_mask,
            )
        else:
            base_dim = depth * args.aspect_ratio
            model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
            num_heads = model_dim // args.head_dim
            config = GPTConfig(
                sequence_len=args.max_seq_len, vocab_size=vocab_size,
                n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
                window_pattern=args.window_pattern,
                bos_token_id=bos_token_id,
                use_flex_doc_mask=args.use_flex_doc_mask,
            )
        with torch.device("meta"):
            model_meta = GPT(config)
        return model_meta

    model = build_model_meta(args.depth, loop_preset=args.loop_preset)
    model_config = model.config
    model_config_kwargs = asdict(model_config)
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
    model.to_empty(device=device)
    model.init_weights()

    # 检查点目录、可选 --sync-dir 与 --auto-resume
    base_dir = get_base_dir()
    output_dirname = args.model_tag if args.model_tag else (args.loop_preset if args.loop_preset else f"d{args.depth}")
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
    os.makedirs(checkpoint_dir, exist_ok=True)
    sync_dir = os.path.abspath(args.sync_dir) if args.sync_dir else ""
    history_path = os.path.join(checkpoint_dir, "metrics_history.jsonl")
    synced_file_cache: dict[str, tuple[int, int]] = {}

    def maybe_sync(reason: str, history_only: bool = False) -> None:
        if not sync_dir or not master_process:
            return
        try:
            if history_only:
                if os.path.isfile(history_path):
                    atomic_sync_file(history_path, os.path.join(sync_dir, "metrics_history.jsonl"))
                return
            sync_checkpoint_dir(
                local_dir=checkpoint_dir,
                sync_dir=sync_dir,
                keep_checkpoints=args.keep_checkpoints,
                synced_cache=synced_file_cache,
                mirror_deletions=(args.keep_checkpoints > 0),
            )
        except Exception as exc:
            print0(f"WARNING: --sync-dir sync failed ({reason}) to {sync_dir}: {exc}")

    resume_step = args.resume_from_step
    if resume_step == -1 and args.auto_resume:
        if master_process:
            found = resolve_auto_resume_step(checkpoint_dir, sync_dir=sync_dir or None, rank=ddp_rank)
        else:
            found = None
        if is_ddp_initialized():
            dist.barrier()
            found = find_resumable_step(checkpoint_dir, rank=ddp_rank)
        if found is not None:
            resume_step = found
            print0(f"Auto-resume found complete checkpoint at step {resume_step} in {checkpoint_dir}")
        else:
            print0(f"Auto-resume enabled: no prior checkpoint found in {checkpoint_dir}; starting fresh at step 0.")

    resuming = resume_step != -1
    if resuming:
        print0(f"Resuming optimization from step {resume_step}")
        model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, resume_step, device, load_optimizer=True, rank=ddp_rank)
        model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
        model.load_state_dict(model_data, strict=True, assign=True)
        del model_data

    # -------------------------------------------------------------------------
    # FP8 训练初始化与管理（必须在 torch.compile 之前完成）
    if args.fp8:
        if device_type != "cuda":
            print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
        else:
            from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
            import torch.nn as nn

            def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
                if not isinstance(mod, nn.Linear):
                    return False
                if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                    return False
                if min(mod.in_features, mod.out_features) < 128:
                    return False
                return True

            fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
            num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
            convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
            num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
            num_skipped = num_linear - num_fp8
            print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

    @contextmanager
    def disable_fp8(target_model):
        """临时将 Float8Linear 模块替换为 Linear 进行 BF16 评测。"""
        fp8_locations = []
        for name, module in target_model.named_modules():
            if 'Float8' in type(module).__name__:
                if '.' in name:
                    parent_name, attr_name = name.rsplit('.', 1)
                    parent = target_model.get_submodule(parent_name)
                else:
                    parent = target_model
                    attr_name = name
                fp8_locations.append((parent, attr_name, module))

        if not fp8_locations:
            yield
            return

        for parent, attr_name, fp8_module in fp8_locations:
            linear = Linear(
                fp8_module.in_features,
                fp8_module.out_features,
                bias=fp8_module.bias is not None,
                device="meta",
                dtype=fp8_module.weight.dtype,
            )
            linear.weight = fp8_module.weight
            if fp8_module.bias is not None:
                linear.bias = fp8_module.bias
            setattr(parent, attr_name, linear)

        try:
            yield
        finally:
            for parent, attr_name, fp8_module in fp8_locations:
                setattr(parent, attr_name, fp8_module)

    # -------------------------------------------------------------------------
    # 编译模型
    orig_model = model
    model = torch.compile(model, dynamic=False)

    # -------------------------------------------------------------------------
    # 缩放法则（Scaling laws）与训练周期 / 批大小 / 学习率 / 权重衰减计算
    param_counts = orig_model.num_scaling_params()
    print0("Parameter counts:")
    for key, value in param_counts.items():
        print0(f"{key:24s}: {value:,}")
    num_params = param_counts['total']
    num_flops_per_token = orig_model.estimate_flops()
    print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    def get_scaling_params(m):
        p_counts = m.num_scaling_params()
        return p_counts['transformer_matrices'] + p_counts['lm_head']

    num_scaling_params = get_scaling_params(orig_model)
    ref_ratio = args.target_param_data_ratio if args.target_param_data_ratio > 0 else 12.0

    # 始终使用标准稠密 d12 (d=768) 作为 D_REF 参考基准
    d12_ref = build_model_meta(12, loop_preset="")
    D_REF = ref_ratio * get_scaling_params(d12_ref)

    # 1) 批大小（支持手动覆盖或按目标 token 规模自动推导）
    est_horizon_tokens = (
        args.target_tokens
        if args.target_tokens > 0
        else int(ref_ratio * num_scaling_params)
    )
    total_batch_size = args.total_batch_size
    if total_batch_size == -1:
        batch_size_ratio = est_horizon_tokens / D_REF
        predicted_batch_size = B_REF * batch_size_ratio ** 0.383
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))
        print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

    # 2) 先精确计算训练迭代数与真实总 token 数（用于正确缩放 weight_decay）
    num_iterations, total_tokens, horizon_source = compute_training_horizon(
        num_iterations_arg=args.num_iterations,
        target_tokens_arg=args.target_tokens,
        target_flops_arg=args.target_flops,
        target_param_data_ratio_arg=args.target_param_data_ratio,
        total_batch_size=total_batch_size,
        num_flops_per_token=num_flops_per_token,
        num_scaling_params=num_scaling_params,
    )
    print0(f"Training horizon ({horizon_source}): {num_iterations:,} iterations | {total_tokens:,} tokens")
    print0(f"Tokens : Scaling params ratio: {total_tokens / num_scaling_params:.2f}")
    print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

    # 3) 学习率批大小缩放
    batch_lr_scale = 1.0
    batch_ratio = total_batch_size / B_REF
    if batch_ratio != 1.0:
        batch_lr_scale = batch_ratio ** 0.5
        print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

    # 4) 按真实总训练 token 数（total_tokens）缩放 Muon 权重衰减，避免长训过衰减
    weight_decay_scaled = compute_scaled_weight_decay(
        base_weight_decay=args.weight_decay,
        total_batch_size=total_batch_size,
        total_tokens=total_tokens,
        d_ref=D_REF,
        b_ref=B_REF,
    )
    if weight_decay_scaled != args.weight_decay:
        print0(
            f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} "
            f"(D_REF={D_REF:,.0f}, total_tokens={total_tokens:,})"
        )

    # -------------------------------------------------------------------------
    # 初始化优化器
    optimizer = orig_model.setup_optimizer(
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        matrix_lr=args.matrix_lr * batch_lr_scale,
        weight_decay=weight_decay_scaled,
    )

    if resuming:
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

    # -------------------------------------------------------------------------
    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    if scaler is not None:
        print0("GradScaler enabled for fp16 training")

    # -------------------------------------------------------------------------
    # 初始化 train/val 数据加载器
    dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, args.device_batch_size, args.max_seq_len, split="train",
        device=device, resume_state_dict=dataloader_resume_state_dict,
    )
    build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device,
    )
    x, y, dataloader_state_dict = next(train_loader)

    # 调度器
    def get_lr_multiplier(it):
        warmup_iters = args.warmup_steps
        warmdown_iters = round(args.warmdown_ratio * num_iterations)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif warmdown_iters == 0 or it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = max(0.0, (num_iterations - it) / warmdown_iters)
            return progress * 1.0 + (1 - progress) * args.final_lr_frac

    def get_muon_momentum(it):
        warmdown_iters = max(1, round(args.warmdown_ratio * num_iterations))
        warmdown_start = num_iterations - warmdown_iters
        if it < 400:
            frac = it / 400
            return (1 - frac) * 0.85 + frac * 0.97
        elif it >= warmdown_start:
            progress = min(1.0, (it - warmdown_start) / warmdown_iters)
            return 0.97 * (1 - progress) + 0.90 * progress
        else:
            return 0.97

    def get_weight_decay(it):
        return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / max(1, num_iterations)))

    # -------------------------------------------------------------------------
    # 训练循环状态
    run_wall_start = time.perf_counter()
    if not resuming:
        step = 0
        val_bpb = None
        min_val_bpb = float("inf")
        smooth_train_loss = 0.0
        total_training_time = 0.0
        prior_wall_s = 0.0
    else:
        step = int(meta_data["step"])
        loop_state = meta_data["loop_state"]
        val_bpb = meta_data["val_bpb"]
        min_val_bpb = loop_state["min_val_bpb"]
        smooth_train_loss = loop_state["smooth_train_loss"]
        total_training_time = loop_state["total_training_time"]
        prior_wall_s = float(loop_state.get("wall_s", total_training_time))

    last_mfu = None

    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

    def save_now(step_val: int, reason: str) -> None:
        wall_now = prior_wall_s + (time.perf_counter() - run_wall_start)
        save_checkpoint(
            checkpoint_dir,
            step_val,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step_val,
                "val_bpb": val_bpb,
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": {
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    "wall_s": wall_now,
                },
            },
            rank=ddp_rank,
        )
        if args.keep_checkpoints > 0:
            prune_checkpoints(checkpoint_dir, keep_last=args.keep_checkpoints, rank=ddp_rank)
        maybe_sync(reason)

    if resuming and step >= num_iterations:
        print0(f"Checkpoint step {step} already reached target num_iterations={num_iterations}; nothing left to train.")
        wandb_run.finish()
        compute_cleanup()
        return

    # 开始训练！
    while True:
        last_step = step >= num_iterations
        skip_resumed_step = resuming and step == resume_step and not last_step
        flops_so_far = num_flops_per_token * total_batch_size * step
        eval_ran = False
        core_results = None

        # 定期：评测验证集 bpb（所有 rank 参与；刚恢复的同一步跳过重复评测）
        if args.eval_every > 0 and not skip_resumed_step and (last_step or step % args.eval_every == 0):
            model.eval()
            val_loader = build_val_loader()
            eval_steps = max(1, args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size))
            with disable_fp8(model):
                val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
            print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
            if val_bpb < min_val_bpb:
                min_val_bpb = val_bpb
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "val/bpb": val_bpb,
            })
            eval_ran = True
            model.train()

        # 定期：评估 CORE 指标（临时关闭 use_flex_doc_mask 防变长 prompt 反复重编译）
        if args.core_metric_every > 0 and not skip_resumed_step and (last_step or (step > 0 and step % args.core_metric_every == 0)):
            model.eval()
            prev_flex = orig_model.config.use_flex_doc_mask
            orig_model.config.use_flex_doc_mask = False
            try:
                with disable_fp8(orig_model):
                    core_results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
            finally:
                orig_model.config.use_flex_doc_mask = prev_flex
            print0(f"Step {step:05d} | CORE metric: {core_results['core_metric']:.4f}")
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "core_metric": core_results["core_metric"],
                "centered_results": core_results["centered_results"],
            })
            eval_ran = True
            model.train()

        if eval_ran and master_process:
            wall_now = prior_wall_s + (time.perf_counter() - run_wall_start)
            append_metrics_history(history_path, {
                "step": step,
                "tokens": step * total_batch_size,
                "val_bpb": float(val_bpb) if val_bpb is not None else None,
                "core_metric": float(core_results["core_metric"]) if core_results is not None else None,
                "centered_results": core_results["centered_results"] if core_results is not None else None,
                "mfu": float(last_mfu) if last_mfu is not None else None,
                "wall_s": wall_now,
                "train_s": total_training_time,
            })
            if not (last_step or (step > 0 and step != resume_step and args.save_every > 0 and step % args.save_every == 0)):
                maybe_sync(f"eval_step_{step}", history_only=True)

        # 定期：从模型采样（仅在主进程上）
        if args.sample_every > 0 and master_process and not skip_resumed_step and (last_step or (step > 0 and step % args.sample_every == 0)):
            model.eval()
            prompts = [
                "The capital of France is",
                "The chemical symbol of gold is",
                "If yesterday was Friday, then tomorrow will be",
                "The opposite of hot is",
                "The planets of the solar system are:",
                "My favorite color is",
                "If 5*x + 3 = 13, then x is",
            ]
            engine = Engine(orig_model, tokenizer)
            for prompt in prompts:
                tokens = tokenizer(prompt, prepend="<|bos|>")
                with disable_fp8(orig_model):
                    sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
                print0(tokenizer.decode(sample[0]))
            model.train()

        # 保存检查点：在运行结束时，或每隔 save_every 步（除了第 0 步或刚恢复的同一步）
        if last_step or (step > 0 and step != resume_step and args.save_every > 0 and step % args.save_every == 0):
            save_now(step, "final" if last_step else f"step_{step}")

        if last_step:
            break

        if stop_requested:
            print0(f"Signal {stop_signal} received before step {step}; saving checkpoint and exiting cleanly...")
            save_now(step, f"signal_{stop_signal}_step_{step}")
            wandb_run.finish()
            compute_cleanup()
            raise SystemExit(130 if stop_signal == signal.SIGINT else 143)

        # ---------------------------------------------------------------------
        # 单个训练步
        synchronize()
        t0 = time.time()
        for micro_step in range(grad_accum_steps):
            loss = model(x, y)
            train_loss = loss.detach()
            loss = loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            x, y, dataloader_state_dict = next(train_loader)
        lrm = get_lr_multiplier(step)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group['kind'] == 'muon':
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        if scaler is not None:
            scaler.unscale_(optimizer)
            if is_ddp_initialized():
                for v in scaler._found_inf_per_device(optimizer).values():
                    dist.all_reduce(v, op=dist.ReduceOp.MAX)
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        model.zero_grad(set_to_none=True)
        train_loss_f = train_loss.item()
        synchronize()
        t1 = time.time()
        dt = t1 - t0
        # ---------------------------------------------------------------------

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(total_batch_size / max(dt, 1e-9))
        flops_per_sec = num_flops_per_token * total_batch_size / max(dt, 1e-9)
        mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size) if math.isfinite(gpu_peak_flops) else 0.0
        last_mfu = mfu
        if step > 10:
            total_training_time += dt
        steps_done = step - 10
        if steps_done > 0:
            avg_time_per_step = total_training_time / steps_done
            remaining_steps = num_iterations - step
            eta_seconds = remaining_steps * avg_time_per_step
            eta_str = f" | eta: {eta_seconds/60:.1f}m"
        else:
            eta_str = ""
        epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
        print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
        if step % 100 == 0:
            log_data = {
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                "train/epoch": epoch,
            }
            wandb_run.log(log_data)

        first_step_of_run = (step == 0) or (resuming and step == resume_step)
        step += 1

        if stop_requested:
            gc.enable()
            print0(f"Signal {stop_signal} received after step {step}; saving checkpoint and exiting cleanly...")
            save_now(step, f"signal_{stop_signal}_step_{step}")
            wandb_run.finish()
            compute_cleanup()
            raise SystemExit(130 if stop_signal == signal.SIGINT else 143)

        if first_step_of_run:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()

    gc.enable()
    gc.collect()
    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time/60:.2f}m")
    if val_bpb is not None:
        print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

    wandb_run.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
