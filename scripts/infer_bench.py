"""
推理基准测试：测量已训练检查点在不同解码 batch size 下的延迟、吞吐量、内存及带宽利用率。

这本身就是一种“评测”：智能指标（如 CORE 等）无法反映模型的运行成本。
架构层面的设计选择（GQA、滑动窗口等）会在此处显现，因此可以从效果与成本两个维度来评估改进。

背景知识：推理包含两个截然不同的阶段。
- Prefill（预填充）阶段并行处理整个 prompt：大矩阵乘法，属于计算密集型（compute-bound）。
- Decode（解码）阶段逐个生成 token：每一步都要重新读取全部权重和 KV cache 来完成少量计算，
  因此属于显存带宽密集型（memory-bandwidth-bound），在算力饱和前增大 batch 几乎是“免费”的。
通过扫描 batch size 可以绘制出这两个阶段之间的延迟与吞吐权衡曲线。
MBU（模型带宽利用率，Model Bandwidth Utilization）是解码阶段对应训练阶段 MFU 的指标：
即达到的字节/秒占 GPU 峰值带宽的比例。它衡量了当前实现距离物理极限的差距。

输出：首先打印易读的信息卡片与表格，stdout 的最后一行是包含相同数据的单行紧凑 JSON，
以便脚本无需解析排版直接使用基准测试结果：

    result = json.loads(subprocess.run([...], capture_output=True, text=True).stdout.splitlines()[-1])

示例：

    # 在单张 GPU 上对 base 模型检查点进行基准测试
    python -m scripts.infer_bench -i base -g d12

    # 对 SFT 模型进行基准测试，自定义扫描参数
    python -m scripts.infer_bench -i sft --batch-sizes 1,4,16,64 --decode-tokens 512

    # 机器可读：提取最后一行
    python -m scripts.infer_bench -i base -g d12 | tail -1 | jq .sweep
"""

import argparse
import json
import time
import torch

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type, get_peak_bandwidth, get_peak_flops
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

# -----------------------------------------------------------------------------
# 测量
# (架构层面的成本统计 - FLOPs、KV cache 字节数 - 定义在 GPT 模型本身：
# estimate_decode_flops, estimate_prefill_flops, kv_bytes_per_token, kv_read_bytes)

def weight_bytes(model):
    """存储的模型参数字节数（每个解码步均需读取全部权重）。"""
    return sum(p.numel() * p.element_size() for p in model.parameters())

def bench_generate(engine, prompt_tokens, batch_size, decode_tokens, temperature):
    """运行一次计时生成。返回测量结果字典。"""
    device = engine.model.get_device()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    generator = engine.generate(prompt_tokens, num_samples=batch_size,
                                max_tokens=decode_tokens, temperature=temperature)
    # 第一次 next() 运行 batch=1 的 prefill，将 KV cache 复制到 batch_size 行，并采样第一个 token：此即为 TTFT。
    t_start = time.perf_counter()
    next(generator)
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t_start

    # 随后的每次 next() 都是所有行的一个解码步。
    step_times = []
    while True:
        t0 = time.perf_counter()
        try:
            next(generator)
        except StopIteration:
            break
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - t0)

    peak_vram = torch.cuda.max_memory_allocated(device)
    return dict(ttft=ttft, step_times=step_times, peak_vram=peak_vram)

def build_prompt(tokenizer, num_tokens):
    """构建长度恰好为 num_tokens 的自然语言 prompt（随机 id 测速虽快，但真实 prompt 可防止 argmax 解码退化）。"""
    paragraph = ("The history of science is the study of the development of science, "
                 "including both the natural and social sciences. Science is a body of "
                 "empirical, theoretical, and practical knowledge about the natural world. ")
    text = paragraph * (num_tokens // 10) # 足够多的 token
    tokens = tokenizer.encode(text, prepend="<|bos|>")
    assert len(tokens) >= num_tokens, "prompt 文本过短，请增加重复次数"
    return tokens[:num_tokens]

# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Inference benchmark")
    parser.add_argument("-i", "--source", type=str, default="base", help="Checkpoint source: base|mid|sft")
    parser.add_argument("-g", "--model-tag", type=str, default=None, help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, default=None, help="Step to load (default = last)")
    parser.add_argument("--prompt-tokens", type=int, default=2048, help="Prompt length for prefill")
    parser.add_argument("--decode-tokens", type=int, default=256, help="Tokens to generate per row")
    parser.add_argument("--batch-sizes", type=str, default="1,8,32,128", help="Comma-separated decode batch sizes")
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    args = parser.parse_args()

    device_type = autodetect_device_type()
    assert device_type == "cuda", "infer_bench currently assumes a CUDA GPU (for timing and VRAM measurement)"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    assert ddp_world_size == 1, "infer_bench is a single GPU benchmark, run without torchrun"

    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    config = model.config
    engine = Engine(model, tokenizer)

    # 截断 prompt 以使 prompt + decode 适配训练上下文长度
    max_prompt = config.sequence_len - args.decode_tokens
    prompt_len = min(args.prompt_tokens, max_prompt)
    if prompt_len < args.prompt_tokens:
        print(f"note: clamping prompt to {prompt_len} tokens so prompt+decode fits sequence_len={config.sequence_len}")
    prompt_tokens = build_prompt(tokenizer, prompt_len)

    # ------------------------------------------------------------------------
    # 静态卡片：测量前根据架构推算的推理成本
    device_name = torch.cuda.get_device_name(device)
    peak_bw = get_peak_bandwidth(device_name)
    peak_flops = get_peak_flops(device_name)
    total_vram = torch.cuda.get_device_properties(device).total_memory
    w_bytes = weight_bytes(model)
    num_params = sum(p.numel() for p in model.parameters())
    kv_store = model.kv_bytes_per_token()
    context_mid = prompt_len + args.decode_tokens // 2 # 代表性的解码上下文长度
    kv_read = model.kv_read_bytes(context_mid)
    # batch 1 时的 tokens/sec 上限：每步至少必须重新读取权重 + KV
    ceiling_bs1 = peak_bw / (w_bytes + kv_read)
    # 显存中除权重外最多可容纳多少行的完整上下文 KV
    max_rows = int((total_vram - w_bytes) / (kv_store * config.sequence_len))

    print("=" * 100)
    print(f"Model: {args.source} {meta.get('model_tag', '')} (step {meta['step']}) | "
          f"depth {config.n_layer}, dim {config.n_embd}, heads {config.n_head}, kv heads {config.n_kv_head} (GQA)")
    print(f"GPU: {device_name} | peak bandwidth {peak_bw/1e12:.2f} TB/s | peak compute {peak_flops/1e12:.0f} TFLOPS | VRAM {total_vram/2**30:.0f} GiB")
    print("-" * 100)
    dtype_counts = {}
    for p in model.parameters():
        dtype_name = str(p.dtype).replace("torch.", "")
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + p.numel()
    param_dtypes = ", ".join(f"{n:,} {dtype_name}" for dtype_name, n in sorted(dtype_counts.items()))
    print(f"Parameters: {num_params:,} ({param_dtypes}) | weight bytes as stored: {w_bytes/2**20:.0f} MiB")
    print(f"KV cache: {kv_store:,} bytes/token stored | {kv_read:,} bytes read/step at context {context_mid} "
          f"(window pattern {config.window_pattern})")
    print(f"Theoretical decode ceiling at batch 1: {ceiling_bs1:,.0f} tok/s | "
          f"max ~{max_rows:,} full-context rows in VRAM")
    print("=" * 100)

    # 上述打印的所有内容也会输出到最后的 JSON 行中供脚本使用
    payload = {
        "source": args.source,
        "step": meta["step"],
        "model_config": meta["model_config"],
        "gpu": device_name,
        # 未知 GPU 设为 None（而非 Infinity），确保最后一行是合法 JSON
        "peak_bandwidth_bytes_per_sec": peak_bw if peak_bw != float("inf") else None,
        "total_vram_bytes": total_vram,
        "num_params": num_params,
        "param_dtypes": dtype_counts,
        "weight_bytes": w_bytes,
        "kv_bytes_per_token": kv_store,
        "kv_read_bytes_per_step": kv_read,
        "context_mid": context_mid,
        "peak_flops_per_sec": peak_flops if peak_flops != float("inf") else None,
        "decode_flops_per_token": model.estimate_decode_flops(context_mid),
        "ceiling_bs1_tok_per_sec": round(ceiling_bs1, 1) if ceiling_bs1 != float("inf") else None,
        "max_full_context_rows": max_rows,
        "prompt_tokens": prompt_len,
        "decode_tokens": args.decode_tokens,
        "temperature": args.temperature,
        "sweep": [],
    }

    # ------------------------------------------------------------------------
    # Prefill 测量：batch 1，单次解码步，因此 TTFT ~= prefill 时间。
    # Prefill 是计算密集型，因此 MFU（而非 MBU）反映其距离 Roofline 的差距。
    bench_generate(engine, prompt_tokens, 1, 2, args.temperature) # 预热
    prefill_result = bench_generate(engine, prompt_tokens, 1, 2, args.temperature)
    prefill_time = prefill_result["ttft"]
    prefill_mfu = 100 * model.estimate_prefill_flops(prompt_len) / prefill_time / peak_flops
    prefill_tok_per_sec = prompt_len / prefill_time
    print(f"Prefill (batch 1, {prompt_len} tokens): {prefill_tok_per_sec:,.0f} tok/s | MFU {prefill_mfu:.1f}%")
    payload["prefill"] = {
        "tok_per_sec": round(prefill_tok_per_sec, 1),
        "mfu_percent": round(prefill_mfu, 2),
        "time_sec": round(prefill_time, 6),
    }

    # ------------------------------------------------------------------------
    # 扫描不同 batch size 的实测数据。Decode 每步都会读取所有权重 + KV：
    # MBU 衡量距离带宽 Roofline 的差距（小 batch 时成为瓶颈），
    # MFU 衡量距离计算 Roofline 的差距（大 batch 时成为瓶颈）。
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]
    header = f"{'batch':>6} {'TTFT ms':>9} {'TPOT ms':>9} {'tok/s':>10} {'MBU %':>7} {'MFU %':>7} {'VRAM GiB':>9} {'steps':>6}"
    print(header)
    print("-" * len(header))
    for batch_size in batch_sizes:
        # 预热（cublas 自动调优、分配器预热、注意力算子）
        bench_generate(engine, prompt_tokens, batch_size, 8, args.temperature)
        # 计时运行
        result = bench_generate(engine, prompt_tokens, batch_size, args.decode_tokens, args.temperature)
        step_times = result["step_times"]
        num_steps = len(step_times)
        if num_steps == 0:
            print(f"{batch_size:>6}  all rows terminated during warmup?! skipping")
            continue
        tpot = sorted(step_times)[num_steps // 2] # 解码步时间的中位数
        tok_per_sec = batch_size * num_steps / sum(step_times)
        # MBU：每个解码步必须传输的字节数 / GPU 能传输的字节数
        bytes_per_step = w_bytes + batch_size * kv_read
        mbu = 100 * (bytes_per_step / tpot) / peak_bw
        # MFU：每个解码步必须执行的 FLOPs / GPU 能执行的 FLOPs
        flops_per_step = batch_size * model.estimate_decode_flops(context_mid)
        mfu = 100 * (flops_per_step / tpot) / peak_flops
        vram_gib = result["peak_vram"] / 2**30
        note = "" if num_steps == args.decode_tokens - 1 else f" (early stop @ {num_steps})"
        print(f"{batch_size:>6} {result['ttft']*1e3:>9.1f} {tpot*1e3:>9.2f} {tok_per_sec:>10,.0f} "
              f"{mbu:>7.1f} {mfu:>7.2f} {vram_gib:>9.2f} {num_steps:>6}{note}")
        payload["sweep"].append({
            "batch_size": batch_size,
            "ttft_sec": round(result["ttft"], 6), # 微秒级精度，对挂钟时间足够精确
            "tpot_sec": round(tpot, 6),
            "tok_per_sec": round(tok_per_sec, 1),
            "mbu_percent": round(mbu, 2),
            "mfu_percent": round(mfu, 4), # 小 batch 下解码 MFU 很小，保留足够有效数字

            "peak_vram_bytes": result["peak_vram"],
            "decode_steps": num_steps,
        })

    # stdout 的最后一行是整次运行的机器可读版本
    print("-" * len(header))
    print(json.dumps(payload))

    compute_cleanup()

if __name__ == "__main__":
    main()
