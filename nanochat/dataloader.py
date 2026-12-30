"""
预训练的分布式数据加载器。

BOS 对齐的 best-fit（最佳适配）打包：
   - 每一行都以 BOS token 开头
   - 文档使用 best-fit 算法打包，以最小化裁剪
   - 当没有文档能放入剩余空间时，裁剪一个文档来精确填满
   - 100% 利用率（无 padding），T=2048 时约 35% 的 token 被裁剪丢弃

与原始的 tokenizing_distributed_data_loader 相比：
BOS 对齐会因裁剪损失约 35% 的 token，但保证了 train/val 批次中
更少出现"令人困惑"的 token，因为现在每个 token 都能回看到 BOS token，
并看到该文档的完整上下文。

如果你的数据非常有限且文档很长，可以回退到原始实现：
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files

def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """
    遍历 parquet 文件，产出文档批次（文本字符串列表）的无限迭代器。

    处理 DDP 分片和近似断点续训。每次 yield 的是 (text_batch, (pq_idx, rg_idx, epoch))，
    其中 text_batch 是文档字符串列表，索引用于记录位置以便恢复训练，
    epoch 统计数据集被完整循环了多少遍（从 1 开始）。
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train" # rank 0 且为 train split 时才会警告 legacy 数据
    parquet_paths = list_parquet_files(warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    pq_idx = resume_pq_idx
    epoch = resume_epoch

    while True:  # 无限迭代（多 epoch）
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # 如果断点续训且处于同一个文件，则从恢复点开始，否则从 DDP rank 开始
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1  # 前进 1 个位置，这样恢复后不会重复数据
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None  # 只做这一次
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000
):
    """
    带 BOS 对齐和 Best-Fit 裁剪的 dataloader。

    与简单的贪心裁剪相比，通过在缓冲区中寻找合适的文档来减少 token 浪费，
    同时保持 100% 的利用率（无 padding）。

    每一行的算法：
    1. 从缓冲的文档中，挑选能整篇放下且最大的文档
    2. 重复，直到没有文档能放下
    3. 当什么都放不下时，裁剪一个文档来精确填满剩余空间

    关键性质：
    - 每一行都以 BOS 开头
    - 100% 利用率（无 padding，每个 token 都会参与训练）
    - 大约 35% 的 token 会因裁剪而被丢弃
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    pq_idx, rg_idx, epoch = 0, 0, 1

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    # 只预分配一次缓冲区：布局是 [inputs (B*T) | targets (B*T)]
    # 这样我们可以得到连续的视图，并且只做一次 HtoD 传输
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # 用于拼行，避免创建 Python 列表
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # CPU 暂存区（staging area）
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # 设备端缓冲区
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # 一些视图，方便使用
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # 确保缓冲区里有文档
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # 寻找能整篇放下且最大的文档
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # 没有文档能放下——裁剪缓冲区中最短的一个填满剩余空间，使浪费最小
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        # 拷贝到 pinned CPU 缓冲区，然后做一次 HtoD 传输
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}

        # 单次 HtoD 拷贝到持久 GPU 缓冲区并产出
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """ 辅助函数：产出时省略 state_dict。 """
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
