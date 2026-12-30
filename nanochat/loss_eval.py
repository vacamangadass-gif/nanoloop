"""
一批用于评估基座模型的辅助函数。
"""
import math
import torch
import torch.distributed as dist

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    与朴素的"平均损失"不同，本函数返回每字节比特数（bpb, bits per byte），
    这是一个与分词词表大小无关的指标，意味着即使你改变词表大小，比较结果依然
    是"苹果对苹果"。实现方式：不直接计算平均损失，而是分别累加
    所有目标 token 的总损失和总字节数，再相除。这样损失就按目标 token
    所代表的字节数做了归一化。

    额外复杂度的原因：
    1) 所有"普通"token 按 token 的字节长度归一化
    2) 特殊 token（例如 <|bos|>）不计入指标——它们会被掩码掉。
    3) 被显式掩码的 token（使用 ignore_index，例如 -1）不计入指标。

    除了 loss 之外，我们还需要 token_bytes 张量：
    它是一个形状为 (vocab_size,) 的一维张量，表示每个 token id 对应的字节数，
    如果该 token 不应被计数（例如特殊 token），则为 0。
    """
    # 记录损失
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none') # (B, T)
        loss2d = loss2d.view(-1) # 展平
        y = y.view(-1) # 展平
        if (y.int() < 0).any(): # mps 目前没有 int64 的 < 0 内核，只有 int32
            # 如果某些目标 token 是 ignore_index（例如 -1），走稍微复杂的代码路径
            # 任何 < 0 的目标 token 都应被忽略：不要用负数索引 token_bytes
            valid = y >= 0
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # 把有效目标映射到其字节长度；被忽略的目标贡献 0 字节
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            # 快速路径：没有被忽略的目标，可以直接索引
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    # 跨所有 rank 做求和归约
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # 都移到 CPU，计算 bpb 并返回
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes == 0:
        return float('inf')
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb
