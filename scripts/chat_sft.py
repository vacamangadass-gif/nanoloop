"""
模型的监督微调（SFT）。
运行方式：

python -m scripts.chat_sft

或者使用 torchrun 进行分布式训练：

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --device-batch-size=16
"""

import gc
import argparse
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from dataclasses import asdict
import time
import wandb
import torch
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_model, load_optimizer_state
from nanochat.loss_eval import evaluate_bpb
import torch.distributed as dist
from nanochat.flash_attention import HAS_FA3
from nanochat.engine import Engine
from scripts.chat_eval import run_chat_eval

from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# 日志记录
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# 运行环境
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# 模型加载
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--load-optimizer", type=int, default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
# 训练周期
parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
# 批大小（默认：继承自预训练检查点）
parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--total-batch-size", type=int, default=None, help="total batch size in tokens (default: inherit from pretrain)")
# 优化设置（默认：继承自预训练检查点）
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# 评测
parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--chatcore-every", type=int, default=200, help="evaluate ChatCORE metric every N steps (-1 = disable)")
parser.add_argument("--chatcore-max-cat", type=int, default=-1, help="max problems per categorical task for ChatCORE")
parser.add_argument("--chatcore-max-sample", type=int, default=24, help="max problems per generative task for ChatCORE")
# 数据混合配比
parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# 初始化计算环境
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU 对 CPU/MPS 没有意义

# wandb 日志初始化
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-sft", name=args.run, config=user_config)

# Flash Attention 状态
if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

# 加载模型与分词器
model, tokenizer, meta = load_model("base", device, phase="train", model_tag=args.model_tag, step=args.model_step)

# 从预训练检查点继承训练超参数（None = 继承，显式给定值 = 覆盖）
pretrain_user_config = meta.get("user_config", {})
for name, fallback, source in [
    ("max_seq_len",       2048,  meta),
    ("device_batch_size", 32,    meta),
    ("total_batch_size",  524288, meta),
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    arg_val = getattr(args, name)
    pretrain_val = source.get(name)
    if arg_val is None:
        resolved = pretrain_val if pretrain_val is not None else fallback
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from pretrained checkpoint")
    elif pretrain_val is not None and arg_val != pretrain_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}")
    else:
        print0(f"Using {name}={arg_val}")

orig_model = model
model = torch.compile(model, dynamic=False)
depth = model.config.n_layer
num_flops_per_token = model.estimate_flops()
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # 单个 rank 每次迭代的 tokens
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # 所有 rank 每次迭代的总 tokens
assert args.total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({args.total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
token_bytes = get_token_bytes(device=device)

# 初始化优化器（MuonAdamW 组合：矩阵参数用 Muon，其余用 AdamW）
# 注意预训练在结束时将 weight_decay 降至零，因此 SFT 继续保持为零
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)

# 可选地从预训练检查点热启动优化器（动量缓冲区等）
# 注意：load_state_dict 会用预训练值覆盖 param_group 元数据（学习率、beta 等）。
# 由于预训练退火使学习率接近 0，因此加载后我们必须保存并恢复我们崭新的 SFT 学习率。
base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_data = load_optimizer_state("base", device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step)
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
        print0("Loaded optimizer state from pretrained checkpoint (momentum buffers only, LRs reset)")
    else:
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer (slightly worse)")

# 用于 fp16 训练的 GradScaler（bf16/fp32 不需要）
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# 将初始学习率覆盖为基础学习率的一个比例
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# SFT 数据混合与 DataLoader
train_tasks = [
    SmolTalk(split="train"), # 46 万行通用对话数据
    *[MMLU(subset="all", split="auxiliary_train") for _ in range(args.mmlu_epochs)], # 每个 epoch 10 万行
    *[GSM8K(subset="main", split="train") for _ in range(args.gsm8k_epochs)], # 每个 epoch 8000 行
]
train_dataset = TaskMixture(train_tasks)
print0(f"Training mixture: {len(train_dataset):,} rows (MMLU x{args.mmlu_epochs}, GSM8K x{args.gsm8k_epochs})")
val_dataset = TaskMixture([
    SmolTalk(split="test"), # 测试集中有 2.4 万行
    MMLU(subset="all", split="test", stop=5200), # 测试集中有 1.4 万行，仅使用 5200 行以匹配训练比例
    GSM8K(subset="main", split="test", stop=420), # 测试集中有 1320 行，仅使用 420 行以匹配训练比例
]) # 总计：24K + 5.2K + 0.42K ~= 29.6K 行
# DataLoader 在此处定义，它产生形状为 (device_batch_size, max_seq_len) 的 2D 张量 inputs, targets
# 难点在于我们无法预先获知最终的 num_iterations。因此我们创建
# 这两个全局变量，并在数据生成器内部进行更新。
last_step = False # 当到达训练数据集末尾时将其置为 True
approx_progress = 0.0 # 在整个 epoch 期间从 0 递增到 1
current_epoch = 1 # 跟踪当前 epoch 用于日志记录
def sft_data_generator_bos_bestfit(split, buffer_size=100):
    """
    用于 SFT 的 BOS 对齐数据加载器，采用最佳适应填充（bestfit-pad）打包算法。

    批次中的每一行均以 BOS（对话开头）起始。
    对话使用最佳适应（best-fit）算法打包。当没有对话能塞入剩余空间时，
    该行将被填充（而非截断），以确保永远不会丢弃任何 token。
    填充位置对应的 target 将被遮蔽为 -1（交叉熵损失的 ignore_index）。
    """
    global last_step, approx_progress, current_epoch
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset = train_dataset if split == "train" else val_dataset
    dataset_size = len(dataset)
    assert dataset_size > 0
    row_capacity = args.max_seq_len + 1  # +1 用于最后一个位置的 target
    bos_token = tokenizer.get_bos_token_id()

    # 对话缓冲区：(token_ids, loss_mask) 元组列表
    conv_buffer = []
    cursor = ddp_rank  # 每个 rank 处理不同的对话（用于抓取数据）
    consumed = ddp_rank  # 独立于缓冲逻辑跟踪实际消耗的数据量
    epoch = 1
    it = 0  # 迭代计数器

    def refill_buffer():
        nonlocal cursor, epoch
        while len(conv_buffer) < buffer_size:
            conversation = dataset[cursor]
            ids, mask = tokenizer.render_conversation(conversation)
            conv_buffer.append((ids, mask))
            cursor += ddp_world_size
            if cursor >= dataset_size:
                cursor = cursor % dataset_size
                epoch += 1
                # 注意：last_step 现在基于消耗量触发，而非数据抓取

    while True:
        rows = []
        mask_rows = []
        row_lengths = []  # 跟踪每行的实际内容长度（不含填充）
        for _ in range(args.device_batch_size):
            row = []
            mask_row = []
            padded = False
            while len(row) < row_capacity:
                # 确保缓冲区中有对话
                while len(conv_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - len(row)

                # 寻找能够完整塞入的最大对话
                best_idx = -1
                best_len = 0
                for i, (conv, _) in enumerate(conv_buffer):
                    conv_len = len(conv)
                    if conv_len <= remaining and conv_len > best_len:
                        best_idx = i
                        best_len = conv_len

                if best_idx >= 0:
                    # 找到了适合的对话 - 完整使用它
                    conv, conv_mask = conv_buffer.pop(best_idx)
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                    consumed += ddp_world_size  # 跟踪实际消耗量
                else:
                    # 没有对话能塞入 - 填充剩余部分而非裁剪
                    # 这样可以确保我们绝不会丢弃任何 token
                    content_len = len(row)
                    row.extend([bos_token] * remaining)  # 填充 BOS token
                    mask_row.extend([0] * remaining)
                    padded = True
                    break  # 该行现已填满（带有填充）

            # 跟踪内容长度：若无填充则为整行长度，否则为填充前的长度
            if padded:
                row_lengths.append(content_len)
            else:
                row_lengths.append(row_capacity)
            rows.append(row[:row_capacity])
            mask_rows.append(mask_row[:row_capacity])

        # 满足指定 num_iterations 时的停止条件
        it += 1
        if 0 < args.num_iterations <= it and split == "train":
            last_step = True

        # 更新进度跟踪（基于 consumed 而非 cursor，以计入缓冲影响）
        if split == "train":
            current_epoch = epoch
            if args.num_iterations > 0:
                approx_progress = it / args.num_iterations
            else:
                approx_progress = consumed / dataset_size
            # 当消耗完整个数据集时触发 last_step（而不是等 cursor 回绕）
            if consumed >= dataset_size:
                last_step = True

        # 构建张量
        use_cuda = device_type == "cuda"
        batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
        inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
        targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()

        # 应用来自 render_conversation 的损失掩码（assistant 回复为 mask=1，
        # user prompt、BOS、特殊 token、工具输出为 mask=0）。mask[1:] 与 targets 对齐（错开 1 位）。未掩码位置设为 -1 (ignore_index)。
        mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)
        mask_targets = mask_tensor[:, 1:].to(device=device)
        targets[mask_targets == 0] = -1

        # 在 targets 中遮蔽填充位置（设为 -1 = ignore_index）
        # 对于每一行，targets 中 >= (content_length - 1) 的位置应被遮蔽
        for i, content_len in enumerate(row_lengths):
            if content_len < row_capacity:
                targets[i, content_len-1:] = -1

        yield inputs, targets

train_loader = sft_data_generator_bos_bestfit("train")
build_val_loader = lambda: sft_data_generator_bos_bestfit("val")
progress = 0 # 在整个 epoch 期间从 0 递增到 1

# 学习率调度（线性预热、常数、线性退火）
# 形式与 base_train 相同，但使用进度 (0→1) 而非绝对步数，
# 因为 SFT 并不总是能预先知道 num_iterations（由数据集驱动停止）。
def get_lr_multiplier(progress):
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

# Muon 优化器的动量调度器
def get_muon_momentum(it):
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

# -----------------------------------------------------------------------------
# 训练循环
x, y = next(train_loader) # 预取第一批数据
min_val_bpb = float("inf")
smooth_train_loss = 0 # 训练损失的 EMA
ema_beta = 0.9 # EMA 衰减因子
total_training_time = 0 # 训练总挂钟时间
step = 0
while True:
    flops_so_far = num_flops_per_token * args.total_batch_size * step

    # 在分布式环境下跨所有 rank 同步 last_step 以避免死锁
    if ddp:
        last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        last_step = bool(last_step_tensor.item())

    # 定期：评测验证集 bpb（所有 rank 参与）
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # 定期：评估 ChatCORE 指标（所有 rank 参与）
    # 使用原始未编译模型，因为输入形状会不断变化
    chatcore_results = {}
    if args.chatcore_every > 0 and (last_step or (step > 0 and step % args.chatcore_every == 0)):
        model.eval()
        engine = Engine(orig_model, tokenizer)
        all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
        categorical_tasks = {'ARC-Easy', 'ARC-Challenge', 'MMLU'}
        baseline_accuracies = {
            'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25,
            'GSM8K': 0.0, 'HumanEval': 0.0,
        }
        task_results = {}
        for task_name in all_tasks:
            limit = args.chatcore_max_cat if task_name in categorical_tasks else args.chatcore_max_sample
            max_problems = None if limit < 0 else limit  # -1 表示无限制
            acc = run_chat_eval(task_name, orig_model, tokenizer, engine,
                                batch_size=args.device_batch_size, max_problems=max_problems)
            task_results[task_name] = acc
            print0(f"  {task_name}: {100*acc:.2f}%")
        # 计算 ChatCORE 指标（居中准确率的均值，范围从 0=随机 到 1=完美）
        def centered_mean(tasks):
            return sum((task_results[t] - baseline_accuracies[t]) / (1.0 - baseline_accuracies[t]) for t in tasks) / len(tasks)
        chatcore = centered_mean(all_tasks)
        chatcore_cat = centered_mean(categorical_tasks)
        print0(f"Step {step:05d} | ChatCORE: {chatcore:.4f} | ChatCORE_cat: {chatcore_cat:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "chatcore_metric": chatcore,
            "chatcore_cat": chatcore_cat,
            **{f"chatcore/{task_name}": acc for task_name, acc in task_results.items()},
        })
        model.train()

    # 运行结束时保存检查点（所有 rank 参与，以便各自保存其优化器分片）
    if last_step:
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # 例如 d12
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_bpb": val_bpb, # 最后一步的 loss
                "model_config": {
                    **asdict(orig_model.config),
                    "sequence_len": args.max_seq_len,
                },
                "user_config": user_config, # 训练脚本的输入参数
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    # -------------------------------------------------------------------------
    # 单个训练步
    # 计算梯度
    synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        loss = model(x, y)
        train_loss = loss.detach() # 用于日志记录
        loss = loss / grad_accum_steps # 每次 .backward() 都是梯度累加 => 在此处归一化损失
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        x, y = next(train_loader) # 在 GPU 忙于前向/反向传播的同时预取下一批数据
        progress = max(progress, approx_progress) # 仅单调递增进度
    # 步进优化器
    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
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
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # 状态
    step += 1

    # 日志记录
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss.item() # 对训练损失进行 EMA
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # 去偏 EMA
    pct_done = 100 * progress
    tok_per_sec = int(args.total_batch_size / dt)
    flops_per_sec = num_flops_per_token * args.total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # 仅计算前 10 步之后的时间
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": current_epoch,
        })

    # 垃圾回收器频繁花费约 500ms 扫描循环引用。
    # 我们进行手动管理以避免训练过程中的停顿。
    if step == 1:
        gc.collect() # 手动回收安装阶段产生的大量垃圾
        gc.freeze() # 冻结所有当前存活对象并从 GC 中排除
        gc.disable() # 彻底禁用 GC，除了：
    elif step % 5000 == 0: # 每 5000 步...
        gc.collect() # 手动回收一次，确保长周期运行安全

# 打印更多统计信息
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")

# 清理
wandb_run.finish() # 结束 wandb 运行
compute_cleanup()
