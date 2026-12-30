"""
通过 "GRPO" 在 GSM8K 上进行强化学习。

我给 GRPO 打上引号是因为最终实现的方案更简单，且更类似于 REINFORCE：

1) 删除了信任域（Trust Region），因此没有针对参考模型的 KL 正则化。
2) 我们是在线策略（On-policy），因此不需要 PPO ratio + clip 截断机制。
3) 我们使用 DAPO 风格的归一化，基于 token 级别而非序列级别。
4) 优势值仅使用 (r - mu)，而非 z-score 归一化 (r - mu)/sigma。

单 GPU：
python -m scripts.chat_rl

8 GPUs：
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=default
"""

import argparse
import os
import itertools
import wandb
import torch
import torch.distributed as dist
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.engine import Engine
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="Reinforcement learning on GSM8K")
# 日志记录
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# 运行环境
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# 模型加载
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
# 训练周期
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
# 批大小 / 采样
parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
parser.add_argument("--examples-per-step", type=int, default=16, help="total examples per optimization step across all ranks")
parser.add_argument("--num-samples", type=int, default=16, help="number of samples per example/question")
# 生成参数
parser.add_argument("--max-new-tokens", type=int, default=256, help="max tokens to generate per sample")
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = disabled)")
# 优化设置
parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
# 评测 / 检查点
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# 初始化计算/精度环境
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # 主进程负责日志记录、保存检查点等

# wandb 日志初始化
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl", name=args.run, config=user_config)

# 初始化模型与分词器
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer) # 用于采样 rollouts

# -----------------------------------------------------------------------------
# Rollout / 采样生成器循环，生成用于训练的样本批次

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")

@torch.no_grad()
def get_batch():
    assistant_end = tokenizer.encode_special("<|assistant_end|>") # 可以使用该 token，仅用于 padding，不计入 loss。
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size) # 每个 rank 负责训练数据中的不同样本
    for example_idx in itertools.cycle(rank_indices):

        # 首先获取包含 user 和 assistant 消息的完整对话
        conversation = train_task[example_idx]

        # 对对话进行分词，删除最后一条 Assistant 消息并为 Assistant 生成补全做准备
        # （即保留 <|assistant_start|>，但删除其后的所有内容）
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # 使用批量生成生成 num_samples 个样本，使用循环避免显存溢出 (OOM)
        model.eval() # 确保模型处于 eval 模式
        generated_token_sequences = []
        masks = []
        num_sampling_steps = args.num_samples // args.device_batch_size # 顺序执行以防止 OOM
        for sampling_step in range(num_sampling_steps):
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF # 取 int32 的正半部分
            generated_token_sequences_batch, masks_batch = engine.generate_batch(
                tokens,
                num_samples=args.device_batch_size,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=seed, # 确保每个采样步使用不同的 seed
            )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        # 计算每个样本的奖励
        rewards = []
        for sample_tokens in generated_token_sequences:
            # 仅获取生成的 tokens（prompt 之后的部分）
            generated_tokens = sample_tokens[prefix_length:]
            # 解码生成的回复
            generated_text = tokenizer.decode(generated_tokens)
            # 计算奖励
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)

        # 对序列进行填充以使其长度对齐
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        # 将序列和 mask 堆叠为 PyTorch 张量
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        # 为 Transformer 生成自回归输入和目标
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone() # clone 避免原位修改：
        targets[mask_ids[:, 1:] == 0] = -1 # <-- 此处进行原位修改。-1 为忽略索引
        # 注意 Engine 对 prompt token 和 tool use token 均返回 mask=0。
        # 因此我们（正确地）不会在 prompt token 或强制生成的 tool use token 上进行训练。
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        # 通过减去均值来计算优势值（而非 z-score (x-mu)/sigma）
        mu = rewards.mean()
        advantages = rewards - mu
        # yield 生成 inputs/targets 为 (B, T) 的 ids，rewards 为 (B,) 的浮点数
        yield generated_token_sequences, inputs, targets, rewards, advantages

# -----------------------------------------------------------------------------
# GSM8K pass@k 的简易评测循环
def run_gsm8k_eval(task, tokenizer, engine,
    max_examples=None,
    num_samples=1,
    max_completion_tokens=256,
    temperature=0.0,
    top_k=50
):
    """
    评测 GSM8K 任务并返回评测结果记录列表。
    在分布式设置下，所有 rank 协同工作，但此函数不会在 rank 之间执行 reduction。
    这是调用方的职责。
    由于评测可能需要较长时间，此函数逐条 yield 记录。
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        # 在 Engine 内部使用批量生成生成 k 个样本
        assert num_samples <= args.device_batch_size # 通常为 True。如果超过可以添加循环...
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        # 检查每个样本的正确性
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({
                "is_correct": is_correct
            })
        # 结构设计留有拓展余地，便于后续支持更复杂的日志记录。
        record = {
            "idx": idx,
            "outcomes": outcomes,
        }
        yield record

# -----------------------------------------------------------------------------
# 训练循环

# 初始化优化器
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)

# 将初始学习率设置为基础学习率的一个比例
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# 学习率调度器：在 num_steps 内线性衰减至零
def get_lr_multiplier(it):
    lrm = 1.0 - it / num_steps
    return lrm

# 计算每个 rank 处理的样本数以达到期望的 examples_per_step
print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}") # 每步总序列批大小
assert args.examples_per_step % ddp_world_size == 0, "Desired examples per step must be divisible by the number of ranks"
examples_per_rank = args.examples_per_step // ddp_world_size # 每张 GPU
print0(f"Calculated examples per rank: {examples_per_rank}")

# 启动训练循环
batch_iterator = get_batch()
for step in range(num_steps):

    # 定期评测模型并记录到 wandb
    if step % args.eval_every == 0:
        model.eval()
        passk = torch.zeros(args.device_batch_size, device=device) # k=1..device_batch_size 的 pass@k
        records_iter = run_gsm8k_eval(val_task, tokenizer, engine, num_samples=args.device_batch_size, max_examples=args.eval_examples, temperature=1.0)
        records = list(records_iter) # 收集所有记录
        for k in range(1, args.device_batch_size + 1):
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item() # 根据总记录数进行归一化
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        wandb_run.log({
            "step": step,
            **log_passk,
        })

    # 在数据集的多个样本上对 rollouts 执行前向/反向传播
    rewards_list = []
    sequence_lengths = []
    for example_step in range(examples_per_rank):
        # 获取训练数据集中对应一个样本的批次
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)
        # 计算损失和梯度
        model.train() # 确保模型处于 train 模式
        # 需要多一层循环，因为绝不能超过 device_batch_size
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            # 取出当前 pass 的 batch
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]
            # 计算对数概率。注意损失计算的是 NLL = -logp，因此取负
            logp = -model(inputs, targets, loss_reduction='none').view_as(inputs) # (B, T)
            # 计算策略梯度目标（PG objective）。注意 ignore_index=-1 确保无效 token 的 loss 为 0。
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()
            # 按照有效 token 数量、pass 数量和 examples_per_rank 进行归一化
            num_valid = (targets >= 0).sum().clamp(min=1)
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)
            # 注意，由于是在线策略（on-policy），因此无需添加 PPO ratio+clip
            # 最后构建我们希望最小化的损失（对应希望最大化的目标）
            loss = -pg_obj
            loss.backward()
            print0(f"Step {step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | loss: {loss.item():.6f} | Average reward: {rewards.mean().item()}")
        # 用于日志记录
        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    # 记录此步 rollouts 表现的大量日志
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    if ddp: # 跨 rank 聚合
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
    wandb_run.log({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
    })

    # 更新模型参数
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    wandb_run.log({
        "step": step,
        "lrm": lrm,
    })

    # 主进程定期保存模型。跳过第 1 步，保存最后一步。
    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # 基于基础模型的深度设置 model_tag
        checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", output_dirname)
        model_config_kwargs = model.config.__dict__ # 利用 GPTConfig 的简易结构，TODO 进一步规范化
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None, # 注意：我们不保存优化器状态
            {
                "model_config": model_config_kwargs,
            }
        )
        print(f"✅ Saved model checkpoint to {checkpoint_dir}")

wandb_run.finish() # 结束 wandb 运行
compute_cleanup()
