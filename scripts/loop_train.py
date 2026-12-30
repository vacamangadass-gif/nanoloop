"""
Single-GPU subprocess trainer for nanochat-loop experiments.

Runs ONE arm per subprocess to isolate torch.compile / Dynamo caches and prevent
adamw_step_fused recompilation limit pollution across architectures. Supports:
  - uint16 memmap datasets (`train.bin`, `val.bin`, `heldout.bin`) + pinned async H2D
  - Dynamic D8more token budget from `D12_ref.estimate_flops() / D8_ref.estimate_flops()`
  - Progressive `--seq-schedule` (e.g. "512:0.3,1024:0.4,2048:0.3")
  - DelayedRec / Best_Combo phase switching (`set_loop_active(False -> True)`)
  - Atomic checkpoints at `out_dir/arm/seed_{seed}`, pruning, SIGINT/SIGTERM save
  - Final val & heldout BPB, causal interventions, and Per-Loop Logit Lens diagnostics
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import re
import json
import time
import math
import signal
import argparse
from dataclasses import asdict

import numpy as np
import torch

from nanochat.common import (
    compute_init,
    compute_cleanup,
    print0,
    get_base_dir,
    autodetect_device_type,
    get_peak_flops,
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
)
from nanochat.gpt import GPT
from nanochat.loop_configs import build_arm_config, SUPPORTED_ARMS
from nanochat.checkpoint_manager import (
    save_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    _atomic_json_save,
)
from nanochat.loss_eval import evaluate_bpb
from scripts.loop_colab import sync_checkpoint_dir


B_REF = 524288  # Reference total batch size for sqrt LR scaling


class EvalForwardAdapter:
    """Adapter exposing orig_model.forward_eval with the evaluate_bpb model interface."""

    def __init__(self, orig_model: GPT, intervention: str | None = None, loop_reps_override: int | None = None):
        self.orig_model = orig_model
        self.intervention = intervention
        self.loop_reps_override = loop_reps_override

    def get_device(self):
        return self.orig_model.get_device()

    def __call__(self, x: torch.Tensor, y: torch.Tensor, loss_reduction: str = "mean") -> torch.Tensor:
        return self.orig_model.forward_eval(
            x,
            y,
            intervention=self.intervention,
            loop_reps_override=self.loop_reps_override,
            loss_reduction=loss_reduction,
        )


class MemmapBatchPrefetcher:
    """
    Zero-copy uint16 memmap slice reader with double-buffered pinned CPU staging
    and asynchronous non_blocking H2D transfer.
    """

    def __init__(self, arr: np.ndarray, device: torch.device, device_batch_tokens: int, wrap: bool = True):
        self.arr = arr
        self.n_tokens = int(len(arr))
        self.device = device
        self.device_batch_tokens = device_batch_tokens
        self.wrap = wrap
        self.use_cuda = device.type == "cuda"

        # Two staging slots so prefetching the next microbatch never races with current backward
        self._cpu_bufs = [
            torch.empty(2 * device_batch_tokens, dtype=torch.long, pin_memory=self.use_cuda)
            for _ in range(2)
        ]
        self._dev_bufs = [
            torch.empty(2 * device_batch_tokens, dtype=torch.long, device=device)
            for _ in range(2)
        ]
        self._slot = 0

    def _read_window_i64(self, cursor: int, count: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Return (x_flat, y_flat, next_cursor, epoch_inc) of length `count`."""
        n = self.n_tokens
        if n <= 1:
            raise ValueError(f"Token array too small (len={n})")

        pos = cursor % n if self.wrap else cursor
        if pos + count + 1 <= n:
            seg = self.arr[pos : pos + count + 1].astype(np.int64)
            x_np = seg[:-1]
            y_np = seg[1:]
            next_pos = pos + count
            epoch_inc = 0
            if self.wrap and next_pos >= n:
                next_pos %= n
                epoch_inc = 1
            return x_np, y_np, next_pos, epoch_inc

        if self.wrap:
            # Wrap cleanly across EOF
            idx = (pos + np.arange(count + 1, dtype=np.int64)) % n
            seg = self.arr[idx].astype(np.int64)
            x_np = seg[:-1]
            y_np = seg[1:]
            next_cursor = pos + count
            epoch_inc = next_cursor // n
            return x_np, y_np, next_cursor % n, int(epoch_inc)

        # Non-wrapping eval path: allow final batch reaching exact EOF by masking the very last target (-1)
        avail = n - pos
        if avail < count:
            raise IndexError(f"Insufficient remaining tokens for eval batch: pos={pos}, count={count}, len={n}")
        x_np = self.arr[pos : pos + count].astype(np.int64)
        y_np = np.empty(count, dtype=np.int64)
        valid_next = min(count, n - (pos + 1))
        if valid_next > 0:
            y_np[:valid_next] = self.arr[pos + 1 : pos + 1 + valid_next].astype(np.int64)
        if valid_next < count:
            y_np[valid_next:] = -1
        return x_np, y_np, pos + count, 0

    def load_batch(self, cursor: int, micro_bs: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        count = micro_bs * seq_len
        if count > self.device_batch_tokens:
            raise ValueError(f"micro_bs * seq_len ({count}) > device_batch_tokens ({self.device_batch_tokens})")
        x_np, y_np, next_cursor, epoch_inc = self._read_window_i64(cursor, count)

        slot = self._slot
        self._slot = 1 - self._slot
        cpu_buf = self._cpu_bufs[slot][: 2 * count]
        dev_buf = self._dev_bufs[slot][: 2 * count]
        cpu_buf[:count].copy_(torch.from_numpy(x_np))
        cpu_buf[count:].copy_(torch.from_numpy(y_np))
        dev_buf.copy_(cpu_buf, non_blocking=self.use_cuda)

        x = dev_buf[:count].view(micro_bs, seq_len)
        y = dev_buf[count:].view(micro_bs, seq_len)
        return x, y, next_cursor, epoch_inc


def parse_seq_schedule(schedule_str: str, default_seq_len: int, device_batch_tokens: int) -> list[tuple[int, float]]:
    """Parse progressive sequence schedule string like '512:0.3,1024:0.4,2048:0.3'."""
    s = schedule_str.strip()
    if not s:
        if device_batch_tokens % default_seq_len != 0:
            raise ValueError(
                f"device_batch_tokens ({device_batch_tokens}) must be divisible by seq_len ({default_seq_len})"
            )
        return [(default_seq_len, 1.0)]

    phases: list[tuple[int, float]] = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --seq-schedule entry '{item}'; expected 'seq:frac'")
        seq_str, frac_str = item.split(":", 1)
        seq = int(seq_str.strip())
        frac = float(frac_str.strip())
        if seq <= 0 or frac <= 0:
            raise ValueError(f"Invalid --seq-schedule entry '{item}'; seq and frac must be > 0")
        if device_batch_tokens % seq != 0:
            raise ValueError(
                f"device_batch_tokens ({device_batch_tokens}) must be divisible by phase seq_len ({seq})"
            )
        phases.append((seq, frac))

    if not phases:
        raise ValueError("Empty --seq-schedule after parsing")
    total_frac = sum(f for _, f in phases)
    if total_frac <= 0:
        raise ValueError("Sum of --seq-schedule fractions must be > 0")
    return [(seq, frac / total_frac) for seq, frac in phases]


def allocate_phase_ranges(phases: list[tuple[int, float]], total_steps: int) -> list[tuple[int, int, int]]:
    """Map phases [(seq, frac), ...] into contiguous [start_step, end_step) intervals summing to total_steps."""
    if len(phases) == 1 or total_steps <= 0:
        return [(phases[0][0], 0, max(0, total_steps))]

    n = len(phases)
    if total_steps >= n:
        # Guarantee every scheduled phase runs at least 1 step (important for short smoke tests)
        counts = [1] * n
        rem = total_steps - n
        raw = [rem * frac for _, frac in phases]
        floors = [int(math.floor(x)) for x in raw]
        for i in range(n):
            counts[i] += floors[i]
        leftover = rem - sum(floors)
        order = sorted(range(n), key=lambda i: raw[i] - floors[i], reverse=True)
        for i in order[:leftover]:
            counts[i] += 1
    else:
        counts = [0] * n
        counts[-1] = total_steps

    ranges: list[tuple[int, int, int]] = []
    cur = 0
    for (seq, _), cnt in zip(phases, counts):
        if cnt > 0:
            ranges.append((seq, cur, cur + cnt))
            cur += cnt
    return ranges


def seq_for_step(phase_ranges: list[tuple[int, int, int]], step: int) -> int:
    """Return active sequence length for a given optimizer step."""
    for seq, start, end in phase_ranges:
        if start <= step < end:
            return seq
    return phase_ranges[-1][0]


def get_lr_multiplier(step: int, total_steps: int, warmup_steps: int, warmdown_ratio: float, final_lr_frac: float) -> float:
    """Linear warmup, constant plateau, linear warmdown to final_lr_frac."""
    eff_warmup = min(warmup_steps, max(1, total_steps // 10)) if total_steps < warmup_steps * 2 else warmup_steps
    eff_warmup = max(1, eff_warmup)
    warmdown_iters = max(0, min(total_steps - eff_warmup, round(warmdown_ratio * total_steps)))
    if step < eff_warmup:
        return (step + 1) / eff_warmup
    if warmdown_iters == 0 or step <= total_steps - warmdown_iters:
        return 1.0
    progress = max(0.0, (total_steps - step) / warmdown_iters)
    return progress * 1.0 + (1.0 - progress) * final_lr_frac


def get_muon_momentum(step: int, total_steps: int, warmdown_ratio: float) -> float:
    """Muon momentum schedule matching nanochat base_train_4090."""
    ramp = min(400, max(1, total_steps // 3))
    warmdown_iters = max(1, round(warmdown_ratio * total_steps))
    warmdown_start = total_steps - warmdown_iters
    if step < ramp:
        frac = step / ramp
        return (1.0 - frac) * 0.85 + frac * 0.97
    if step >= warmdown_start:
        progress = min(1.0, (step - warmdown_start) / warmdown_iters)
        return 0.97 * (1.0 - progress) + 0.90 * progress
    return 0.97


def get_weight_decay(step: int, total_steps: int, base_wd: float) -> float:
    """Cosine decay weight decay to zero over total_steps."""
    return base_wd * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))


def find_resumable_step(ckpt_dir: str, max_allowed_step: int) -> int | None:
    """Find latest complete checkpoint (model + meta + optim) strictly below max_allowed_step."""
    if not os.path.isdir(ckpt_dir):
        return None
    steps = []
    for fname in os.listdir(ckpt_dir):
        m = re.fullmatch(r"model_(\d{6})\.pt", fname)
        if m is None:
            continue
        step = int(m.group(1))
        if step >= max_allowed_step:
            continue
        if (
            os.path.isfile(os.path.join(ckpt_dir, f"meta_{step:06d}.json"))
            and os.path.isfile(os.path.join(ckpt_dir, f"optim_{step:06d}_rank0.pt"))
        ):
            steps.append(step)
    return max(steps) if steps else None


def delete_optimizer_checkpoints(ckpt_dir: str) -> int:
    """Delete optim_*.pt files inside ckpt_dir after training completion."""
    removed = 0
    if not os.path.isdir(ckpt_dir):
        return 0
    for fname in os.listdir(ckpt_dir):
        if fname.startswith("optim_") and fname.endswith(".pt"):
            try:
                os.remove(os.path.join(ckpt_dir, fname))
                removed += 1
            except OSError:
                pass
    return removed


def build_eval_batches(
    arr: np.ndarray,
    device: torch.device,
    device_batch_tokens: int,
    seq_len: int,
    max_eval_tokens: int,
):
    """Yield (x, y) batches sequentially over an eval memmap array using pinned async H2D."""
    eval_tokens = min(len(arr), max_eval_tokens) if max_eval_tokens > 0 else len(arr)
    steps = max(1, eval_tokens // device_batch_tokens)
    micro_bs = device_batch_tokens // seq_len
    loader = MemmapBatchPrefetcher(arr, device, device_batch_tokens, wrap=False)

    def gen():
        cursor = 0
        for _ in range(steps):
            x, y, cursor, _ = loader.load_batch(cursor, micro_bs, seq_len)
            yield x, y

    return gen(), steps


@torch.no_grad()
def evaluate_split(
    orig_model: GPT,
    arr: np.ndarray,
    device: torch.device,
    device_batch_tokens: int,
    seq_len: int,
    token_bytes: torch.Tensor,
    max_eval_tokens: int,
    intervention: str | None = None,
) -> float:
    """Evaluate BPB on a memmap split using orig_model.forward_eval."""
    was_training = orig_model.training
    orig_model.eval()
    try:
        batches, steps = build_eval_batches(arr, device, device_batch_tokens, seq_len, max_eval_tokens)
        adapter = EvalForwardAdapter(orig_model, intervention=intervention)
        return float(evaluate_bpb(adapter, batches, steps, token_bytes))
    finally:
        if was_training:
            orig_model.train()


@torch.no_grad()
def run_logit_lens_diagnostics(
    orig_model: GPT,
    arr: np.ndarray,
    device: torch.device,
    device_batch_tokens: int,
    seq_len: int,
    token_bytes: torch.Tensor,
    max_eval_tokens: int,
    max_batches: int = 16,
) -> dict:
    """Aggregate orig_model.forward_diagnostics across up to max_batches eval batches."""
    was_training = orig_model.training
    orig_model.eval()
    try:
        batches, total_steps = build_eval_batches(arr, device, device_batch_tokens, seq_len, max_eval_tokens)
        n_batches = min(total_steps, max_batches)
        scalar_sums: dict[str, float] = {}
        scalar_counts: dict[str, int] = {}
        rw_sum: list[float] | None = None
        rw_count = 0

        for _ in range(n_batches):
            x, y = next(batches)
            diag = orig_model.forward_diagnostics(x, y, token_bytes=token_bytes)
            for k, v in diag.items():
                if k == "read_weights_mean":
                    if v is not None:
                        if rw_sum is None:
                            rw_sum = [float(val) for val in v]
                        else:
                            for idx, val in enumerate(v):
                                rw_sum[idx] += float(val)
                        rw_count += 1
                elif v is not None:
                    val = float(v)
                    if math.isfinite(val):
                        scalar_sums[k] = scalar_sums.get(k, 0.0) + val
                        scalar_counts[k] = scalar_counts.get(k, 0) + 1

        out: dict = {"batches_evaluated": n_batches}
        for k, s in scalar_sums.items():
            out[k] = s / scalar_counts[k]
        out["read_weights_mean"] = (
            [val / rw_count for val in rw_sum] if (rw_sum is not None and rw_count > 0) else None
        )
        if "pass2_alpha" not in out:
            out["pass2_alpha"] = None
        return out
    finally:
        if was_training:
            orig_model.train()


def compute_safe_steady_tps(
    steady_tokens: int,
    steady_s: float,
    total_tokens: int,
    train_s: float,
) -> tuple[float | None, float | None]:
    """Compute steady_tps safely without risking TypeError if run ends within warm_skip."""
    overall_tps = (total_tokens / train_s) if train_s > 0 else None
    if steady_s > 0 and steady_tokens > 0:
        steady_tps = steady_tokens / steady_s
    else:
        steady_tps = overall_tps
    return steady_tps, overall_tps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GPU subprocess trainer for nanochat-loop")
    parser.add_argument("--arm", type=str, required=True, choices=list(SUPPORTED_ARMS), help="Experiment arm name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=os.path.join(get_base_dir(), "loop_data"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(get_base_dir(), "loop_runs"))
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional mirror directory (e.g. Google Drive) synced atomically on every checkpoint & final metrics.json",
    )
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seq-schedule", type=str, default="", help="Optional progressive schedule e.g. '512:0.3,1024:0.4,2048:0.3'")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=500_000_000)
    parser.add_argument("--total-batch-size", type=int, default=32768)
    parser.add_argument("--device-batch-tokens", type=int, default=32768)
    parser.add_argument("--use-flex-doc-mask", action="store_true")
    parser.add_argument("--window-pattern", type=str, default="L")
    parser.add_argument("--loop-start-frac", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--delete-opt-on-finish", action="store_true")

    # Optional tuning / runtime flags
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--eval-tokens", type=int, default=-1, help="Tokens per eval split (-1 = entire val/heldout bin)")
    parser.add_argument("--resume-from-step", type=int, default=-1)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--embedding-lr", type=float, default=0.3)
    parser.add_argument("--unembedding-lr", type=float, default=0.008)
    parser.add_argument("--matrix-lr", type=float, default=0.02)
    parser.add_argument("--scalar-lr", type=float, default=0.5)
    parser.add_argument("--read-lr", type=float, default=None)
    parser.add_argument("--lora-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.10)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--warmdown-ratio", type=float, default=0.65)
    parser.add_argument("--final-lr-frac", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)

    if args.no_compile:
        torch._dynamo.config.disable = True
    else:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)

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

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    if ddp_world_size != 1:
        raise RuntimeError(f"scripts/loop_train.py is a single-GPU subprocess trainer (world_size={ddp_world_size})")

    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    synchronize = torch.cuda.synchronize if device_type == "cuda" else (lambda: None)
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else (lambda: 0)
    gpu_name = torch.cuda.get_device_name(0) if device_type == "cuda" else device_type.upper()
    gpu_peak_flops = get_peak_flops(gpu_name) if device_type == "cuda" else float("inf")

    print0(f"Arm: {args.arm} | Seed: {args.seed} | Device: {gpu_name} | Dtype: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

    # Load manifest & token_bytes
    data_dir = os.path.abspath(args.data_dir)
    manifest_path = os.path.join(data_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {data_dir}. Run scripts.loop_prep first.")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("dtype") != "uint16":
        raise ValueError(f"Expected uint16 dataset in {manifest_path}, got {manifest.get('dtype')}")
    manifest_vocab = int(manifest["vocab_size"])
    if manifest_vocab != args.vocab_size:
        raise ValueError(f"--vocab-size {args.vocab_size} does not match manifest vocab_size {manifest_vocab}")
    bos_token_id = int(manifest["bos_token_id"])

    token_bytes_path = os.path.join(data_dir, "token_bytes.pt")
    token_bytes = torch.load(token_bytes_path, map_location="cpu", weights_only=True).to(device=device)

    train_arr = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    heldout_arr = np.memmap(os.path.join(data_dir, "heldout.bin"), dtype=np.uint16, mode="r")

    # Validate batch sizes & progressive sequence schedule
    if args.total_batch_size <= 0 or args.device_batch_tokens <= 0:
        raise ValueError("total_batch_size and device_batch_tokens must be > 0")
    if args.total_batch_size % args.device_batch_tokens != 0:
        raise ValueError(
            f"--total-batch-size ({args.total_batch_size}) must be divisible by --device-batch-tokens ({args.device_batch_tokens})"
        )
    grad_accum_steps = args.total_batch_size // args.device_batch_tokens

    phases = parse_seq_schedule(args.seq_schedule, args.seq_len, args.device_batch_tokens)
    max_seq_len = max([args.seq_len] + [s for s, _ in phases])

    # Dynamically compute D8more FLOPs ratio from D12_ref and D8_ref
    d8_cfg = build_arm_config(
        "D8",
        d_model=args.d_model,
        seq_len=max_seq_len,
        vocab_size=args.vocab_size,
        bos_token_id=bos_token_id,
        use_flex_doc_mask=args.use_flex_doc_mask,
        window_pattern=args.window_pattern,
    )
    d12_cfg = build_arm_config(
        "D12",
        d_model=args.d_model,
        seq_len=max_seq_len,
        vocab_size=args.vocab_size,
        bos_token_id=bos_token_id,
        use_flex_doc_mask=args.use_flex_doc_mask,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        d8_flops = GPT(d8_cfg).estimate_flops()
        d12_flops = GPT(d12_cfg).estimate_flops()
    d8more_flops_ratio = float(d12_flops) / float(d8_flops)

    nominal_total_steps = max(1, round(args.tokens / args.total_batch_size))
    d8more_target_steps = max(1, round(nominal_total_steps * d8more_flops_ratio))

    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = d8more_target_steps if args.arm == "D8more" else nominal_total_steps

    effective_target_tokens = total_steps * args.total_batch_size
    if effective_target_tokens > len(train_arr):
        print0(
            f"WARNING: effective_target_tokens ({effective_target_tokens:,}) > train.bin tokens "
            f"({len(train_arr):,}); training will wrap across epochs."
        )
    phase_ranges = allocate_phase_ranges(phases, total_steps)
    loop_switch_step = int(total_steps * args.loop_start_frac)

    print0(
        f"Budget: nominal_steps={nominal_total_steps}, D12/D8_flops={d8more_flops_ratio:.4f}x, "
        f"d8more_steps={d8more_target_steps}, active_total_steps={total_steps}, grad_accum={grad_accum_steps}"
    )
    if len(phase_ranges) > 1:
        print0(f"Progressive seq schedule (steps): {phase_ranges}")

    # Build model
    model_cfg = build_arm_config(
        args.arm,
        d_model=args.d_model,
        seq_len=max_seq_len,
        vocab_size=args.vocab_size,
        bos_token_id=bos_token_id,
        use_flex_doc_mask=args.use_flex_doc_mask,
        window_pattern=args.window_pattern,
    )
    model_cfg_dict = asdict(model_cfg)

    with torch.device("meta"):
        orig_model = GPT(model_cfg)
    orig_model.to_empty(device=device)
    orig_model.init_weights()

    if model_cfg.delayed_loop:
        orig_model.set_loop_active(False)

    param_counts = orig_model.num_scaling_params()
    total_params = param_counts["total"]
    flops_per_token_initial = orig_model.estimate_flops()

    # Deterministic GPU-name-independent checkpoint directory: out_dir / arm / f"seed_{seed}"
    ckpt_dir = os.path.join(os.path.abspath(args.out_dir), args.arm, f"seed_{args.seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    sync_arm_dir = (
        os.path.join(os.path.abspath(args.sync_dir), args.arm, f"seed_{args.seed}")
        if args.sync_dir
        else None
    )
    synced_file_cache: dict[str, tuple[int, int]] = {}

    def maybe_sync(reason: str) -> None:
        if sync_arm_dir is None:
            return
        try:
            sync_checkpoint_dir(
                local_dir=ckpt_dir,
                sync_dir=sync_arm_dir,
                keep_checkpoints=args.keep_checkpoints,
                synced_cache=synced_file_cache,
                mirror_deletions=True,
            )
        except Exception as exc:
            print0(f"WARNING: --sync-dir sync failed ({reason}) to {sync_arm_dir}: {exc}")

    # Check resume state
    resume_step = None
    if not args.no_resume:
        if args.resume_from_step >= 0:
            resume_step = args.resume_from_step
        else:
            resume_step = find_resumable_step(ckpt_dir, total_steps)

    start_step = 0
    token_cursor = 0
    data_epoch = 1
    prior_train_s = 0.0
    prior_wall_s = 0.0
    prior_steady_s = 0.0
    prior_steady_tokens = 0
    prior_peak_bytes = 0
    total_flops_done = 0.0
    min_val_bpb = float("inf")
    last_val_bpb = None
    eval_history: list[dict] = []
    optimizer_data = None

    if resume_step is not None:
        print0(f"Resuming from checkpoint step {resume_step} in {ckpt_dir}...")
        model_data, optimizer_data, meta_data = load_checkpoint(
            ckpt_dir, resume_step, device, load_optimizer=True, rank=0
        )
        model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
        if model_cfg.delayed_loop:
            orig_model.set_loop_active(bool(meta_data.get("loop_active", resume_step >= loop_switch_step)))
        orig_model.load_state_dict(model_data, strict=True, assign=True)
        del model_data

        start_step = int(meta_data["step"])
        token_cursor = int(meta_data.get("token_cursor") or 0)
        data_epoch = int(meta_data.get("data_epoch") or 1)
        prior_train_s = float(meta_data.get("train_s") or 0.0)
        prior_wall_s = float(meta_data.get("wall_s") or 0.0)
        prior_steady_s = float(meta_data.get("steady_s") or 0.0)
        prior_steady_tokens = int(meta_data.get("steady_tokens") or 0)
        prior_peak_bytes = int(meta_data.get("peak_vram_bytes") or 0)
        total_flops_done = float(meta_data.get("total_flops_done") or 0.0)
        raw_min_bpb = meta_data.get("min_val_bpb")
        min_val_bpb = float(raw_min_bpb) if raw_min_bpb is not None else float("inf")
        last_val_bpb = meta_data.get("val_bpb")
        eval_history = list(meta_data.get("eval_history") or [])

    # Setup optimizer AFTER load_state_dict(..., assign=True) so param_groups bind to the restored Parameter objects
    batch_lr_scale = (args.total_batch_size / B_REF) ** 0.5
    optimizer = orig_model.setup_optimizer(
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        matrix_lr=args.matrix_lr * batch_lr_scale,
        weight_decay=args.weight_decay,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        read_lr=(args.read_lr * batch_lr_scale) if args.read_lr is not None else None,
        lora_lr=(args.lora_lr * batch_lr_scale) if args.lora_lr is not None else None,
    )
    if optimizer_data is not None:
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

    # Compile model unless --no-compile
    model = orig_model if args.no_compile else torch.compile(orig_model, dynamic=False)

    train_loader = MemmapBatchPrefetcher(train_arr, device, args.device_batch_tokens, wrap=True)
    run_wall_start = time.perf_counter()

    warm_skip = min(5, max(0, total_steps // 4))
    session_steps = 0
    cooldown_skip_steps = warm_skip
    session_train_s = 0.0
    session_train_tokens = 0
    session_steady_s = 0.0
    session_steady_tokens = 0

    def make_meta(
        step_val: int,
        cursor_val: int,
        epoch_val: int,
        train_s_val: float,
        steady_s_val: float,
        steady_tok_val: int,
        flops_done_val: float,
        val_bpb_val: float | None,
        min_bpb_val: float,
    ) -> dict:
        peak_bytes = max(prior_peak_bytes, int(get_max_memory()))
        return {
            "step": step_val,
            "arm": args.arm,
            "seed": args.seed,
            "val_bpb": val_bpb_val,
            "min_val_bpb": min_bpb_val if math.isfinite(min_bpb_val) else None,
            "model_config": model_cfg_dict,
            "loop_active": bool(getattr(orig_model, "loop_active", True)),
            "token_cursor": cursor_val,
            "data_epoch": epoch_val,
            "train_s": train_s_val,
            "wall_s": prior_wall_s + (time.perf_counter() - run_wall_start),
            "steady_s": steady_s_val,
            "steady_tokens": steady_tok_val,
            "peak_vram_bytes": peak_bytes,
            "total_flops_done": flops_done_val,
            "eval_history": eval_history,
        }

    def save_now(meta_obj: dict, step_val: int, sync: bool = True) -> None:
        save_checkpoint(
            ckpt_dir,
            step_val,
            orig_model.state_dict(),
            optimizer.state_dict(),
            meta_obj,
            rank=0,
        )
        if args.keep_checkpoints > 0:
            prune_checkpoints(ckpt_dir, keep_last=args.keep_checkpoints, rank=0)
        if sync:
            maybe_sync(f"step_{step_val}")

    prev_seq: int | None = None
    step = start_step
    cur_flops_per_token = orig_model.estimate_flops()

    orig_model.train()
    for step in range(start_step, total_steps):
        cur_seq = seq_for_step(phase_ranges, step)
        micro_bs = args.device_batch_tokens // cur_seq

        if prev_seq is not None and cur_seq != prev_seq:
            print0(f"Step {step}: seq-schedule phase change {prev_seq} -> {cur_seq} (micro_bs={micro_bs})")
            cooldown_skip_steps = max(cooldown_skip_steps, 1)
        prev_seq = cur_seq

        if model_cfg.delayed_loop and (not orig_model.loop_active) and step >= loop_switch_step:
            orig_model.set_loop_active(True)
            cur_flops_per_token = orig_model.estimate_flops()
            cooldown_skip_steps = max(cooldown_skip_steps, 1)
            print0(
                f"Step {step}: DelayedRec switched loop_active=True "
                f"(flops/tok={cur_flops_per_token:,})"
            )
        else:
            cur_flops_per_token = orig_model.estimate_flops()

        # Check mid-run eval before step (at step % eval_every == 0, excluding resume step)
        if args.eval_every > 0 and step > start_step and step % args.eval_every == 0:
            val_bpb_mid = evaluate_split(
                orig_model,
                val_arr,
                device,
                args.device_batch_tokens,
                cur_seq,
                token_bytes,
                args.eval_tokens,
            )
            last_val_bpb = val_bpb_mid
            if val_bpb_mid < min_val_bpb:
                min_val_bpb = val_bpb_mid
            steady_tps_now, _ = compute_safe_steady_tps(
                prior_steady_tokens + session_steady_tokens,
                prior_steady_s + session_steady_s,
                step * args.total_batch_size,
                prior_train_s + session_train_s,
            )
            eval_history.append({
                "step": step,
                "seq_len": cur_seq,
                "val_bpb": val_bpb_mid,
                "train_s": prior_train_s + session_train_s,
                "steady_tps": steady_tps_now,
            })
            print0(f"Step {step:05d} | val_bpb={val_bpb_mid:.6f} | steady_tps={steady_tps_now}")

        # Periodic save (excluding step 0 and exact resume step)
        if args.save_every > 0 and step > start_step and step % args.save_every == 0:
            meta_obj = make_meta(
                step,
                token_cursor,
                data_epoch,
                prior_train_s + session_train_s,
                prior_steady_s + session_steady_s,
                prior_steady_tokens + session_steady_tokens,
                total_flops_done,
                last_val_bpb,
                min_val_bpb,
            )
            save_now(meta_obj, step)

        # Clean state snapshot for graceful SIGINT/SIGTERM save
        clean_step = step
        clean_cursor = token_cursor
        clean_epoch = data_epoch

        if stop_requested:
            meta_obj = make_meta(
                clean_step,
                clean_cursor,
                clean_epoch,
                prior_train_s + session_train_s,
                prior_steady_s + session_steady_s,
                prior_steady_tokens + session_steady_tokens,
                total_flops_done,
                last_val_bpb,
                min_val_bpb,
            )
            save_now(meta_obj, clean_step)
            compute_cleanup()
            raise SystemExit(130 if stop_signal == signal.SIGINT else 143)

        synchronize()
        t0 = time.perf_counter()

        lrm = get_lr_multiplier(step, total_steps, args.warmup_steps, args.warmdown_ratio, args.final_lr_frac)
        muon_mom = get_muon_momentum(step, total_steps, args.warmdown_ratio)
        muon_wd = get_weight_decay(step, total_steps, args.weight_decay)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_mom
                group["weight_decay"] = muon_wd

        x, y, token_cursor, ep_inc = train_loader.load_batch(token_cursor, micro_bs, cur_seq)
        data_epoch += ep_inc

        loss_accum = 0.0
        interrupted = False
        for micro_idx in range(grad_accum_steps):
            if stop_requested:
                interrupted = True
                break
            loss = model(x, y)
            if stop_requested:
                interrupted = True
                break
            loss_scaled = loss / grad_accum_steps
            loss_accum += float(loss.detach().item()) / grad_accum_steps
            loss_scaled.backward()

            if micro_idx + 1 < grad_accum_steps:
                if stop_requested:
                    interrupted = True
                    break
                x, y, token_cursor, ep_inc = train_loader.load_batch(token_cursor, micro_bs, cur_seq)
                data_epoch += ep_inc

        if interrupted or stop_requested:
            orig_model.zero_grad(set_to_none=True)
            meta_obj = make_meta(
                clean_step,
                clean_cursor,
                clean_epoch,
                prior_train_s + session_train_s,
                prior_steady_s + session_steady_s,
                prior_steady_tokens + session_steady_tokens,
                total_flops_done,
                last_val_bpb,
                min_val_bpb,
            )
            save_now(meta_obj, clean_step)
            compute_cleanup()
            raise SystemExit(130 if stop_signal == signal.SIGINT else 143)

        if not math.isfinite(loss_accum):
            raise FloatingPointError(f"Non-finite training loss at step {step}: {loss_accum}")

        optimizer.step()
        orig_model.zero_grad(set_to_none=True)
        synchronize()
        dt = time.perf_counter() - t0

        session_steps += 1
        session_train_s += dt
        session_train_tokens += args.total_batch_size
        total_flops_done += float(cur_flops_per_token) * args.total_batch_size

        if cooldown_skip_steps > 0:
            cooldown_skip_steps -= 1
        else:
            session_steady_s += dt
            session_steady_tokens += args.total_batch_size

        if session_steps == 1:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif session_steps % 5000 == 0:
            gc.collect()

        if step == start_step or (step + 1) % 25 == 0 or (step + 1) == total_steps:
            step_tps = args.total_batch_size / max(dt, 1e-9)
            step_mfu = (
                100.0 * (cur_flops_per_token * step_tps) / gpu_peak_flops
                if math.isfinite(gpu_peak_flops)
                else 0.0
            )
            print0(
                f"step {step + 1:05d}/{total_steps:05d} | seq={cur_seq} | loss={loss_accum:.4f} | "
                f"dt={dt * 1000:.1f}ms | tok/s={step_tps:,.0f} | mfu={step_mfu:.2f}% | ep={data_epoch}"
            )

    # Restore GC before final evaluation
    gc.enable()
    gc.collect()

    final_step = total_steps
    total_train_s = prior_train_s + session_train_s
    total_steady_s = prior_steady_s + session_steady_s
    total_steady_tokens = prior_steady_tokens + session_steady_tokens
    total_wall_s = prior_wall_s + (time.perf_counter() - run_wall_start)

    final_seq = seq_for_step(phase_ranges, max(0, final_step - 1))
    flops_per_token_active = orig_model.estimate_flops()

    # Final evaluation on both val.bin and heldout.bin
    orig_model.eval()
    val_bpb = evaluate_split(
        orig_model,
        val_arr,
        device,
        args.device_batch_tokens,
        final_seq,
        token_bytes,
        args.eval_tokens,
    )
    heldout_bpb = evaluate_split(
        orig_model,
        heldout_arr,
        device,
        args.device_batch_tokens,
        final_seq,
        token_bytes,
        args.eval_tokens,
    )
    last_val_bpb = val_bpb
    if val_bpb < min_val_bpb:
        min_val_bpb = val_bpb

    # Flat vs doc-isolated metrics where applicable
    if args.use_flex_doc_mask:
        val_bpb_doc_isolated = val_bpb
        heldout_bpb_doc_isolated = heldout_bpb
        orig_model.config.use_flex_doc_mask = False
        try:
            val_bpb_flat = evaluate_split(
                orig_model,
                val_arr,
                device,
                args.device_batch_tokens,
                final_seq,
                token_bytes,
                args.eval_tokens,
            )
            heldout_bpb_flat = evaluate_split(
                orig_model,
                heldout_arr,
                device,
                args.device_batch_tokens,
                final_seq,
                token_bytes,
                args.eval_tokens,
            )
        finally:
            orig_model.config.use_flex_doc_mask = True
    else:
        val_bpb_flat = val_bpb
        heldout_bpb_flat = heldout_bpb
        val_bpb_doc_isolated = None
        heldout_bpb_doc_isolated = None

    steady_tps, overall_tps = compute_safe_steady_tps(
        total_steady_tokens,
        total_steady_s,
        effective_target_tokens,
        total_train_s,
    )
    eval_history.append({
        "step": final_step,
        "seq_len": final_seq,
        "val_bpb": val_bpb,
        "heldout_bpb": heldout_bpb,
        "train_s": total_train_s,
        "steady_tps": steady_tps,
    })

    # Causal interventions for arms with Read routing (Read_v1 / Static / Best_Combo)
    interventions: dict = {}
    if model_cfg.read_mode != "none":
        for mode in ("normal", "off", "shuffle", "static"):
            interventions[mode] = evaluate_split(
                orig_model,
                val_arr,
                device,
                args.device_batch_tokens,
                final_seq,
                token_bytes,
                args.eval_tokens,
                intervention=mode,
            )

    # Per-Loop Logit Lens + state cosine/drift diagnostics for looped arms
    diagnostics: dict = {}
    if model_cfg.loop_reps > 1 and model_cfg.loop_len > 0 and getattr(orig_model, "loop_active", True):
        diagnostics = run_logit_lens_diagnostics(
            orig_model,
            val_arr,
            device,
            args.device_batch_tokens,
            final_seq,
            token_bytes,
            args.eval_tokens,
        )

    # Save final checkpoint before potentially deleting optimizer files (sync once after metrics.json)
    final_meta = make_meta(
        final_step,
        token_cursor,
        data_epoch,
        total_train_s,
        total_steady_s,
        total_steady_tokens,
        total_flops_done,
        val_bpb,
        min_val_bpb,
    )
    save_now(final_meta, final_step, sync=False)

    if args.delete_opt_on_finish:
        removed_opt = delete_optimizer_checkpoints(ckpt_dir)
        print0(f"Deleted {removed_opt} optimizer checkpoint file(s) in {ckpt_dir}")

    peak_vram_mib = max(prior_peak_bytes, int(get_max_memory())) / (1024.0 * 1024.0)
    rate_for_mfu = steady_tps if steady_tps is not None else overall_tps
    mfu_pct = (
        100.0 * (flops_per_token_active * rate_for_mfu) / gpu_peak_flops
        if (rate_for_mfu is not None and math.isfinite(gpu_peak_flops))
        else None
    )

    metrics = {
        "completed": True,
        "arm": args.arm,
        "seed": args.seed,
        "d_model": args.d_model,
        "seq_len": args.seq_len,
        "max_seq_len": max_seq_len,
        "final_seq_len": final_seq,
        "seq_schedule": args.seq_schedule,
        "vocab_size": args.vocab_size,
        "bos_token_id": bos_token_id,
        "use_flex_doc_mask": bool(args.use_flex_doc_mask),
        "window_pattern": args.window_pattern,
        "device_type": device_type,
        "gpu_name": gpu_name,
        "compiled": not args.no_compile,
        "nominal_tokens": args.tokens,
        "effective_target_tokens": effective_target_tokens,
        "tokens_trained": effective_target_tokens,
        "total_batch_size": args.total_batch_size,
        "device_batch_tokens": args.device_batch_tokens,
        "nominal_total_steps": nominal_total_steps,
        "d8more_flops_ratio": d8more_flops_ratio,
        "d8more_target_steps": d8more_target_steps,
        "total_steps": total_steps,
        "completed_steps": final_step,
        "param_counts": param_counts,
        "params": total_params,
        "flops_per_token": flops_per_token_initial,
        "flops_per_token_active": flops_per_token_active,
        "total_training_flops": total_flops_done,
        "wall_s": total_wall_s,
        "train_s": total_train_s,
        "steady_s": total_steady_s,
        "steady_tokens": total_steady_tokens,
        "steady_tps": steady_tps,
        "overall_tps": overall_tps,
        "mfu_pct": mfu_pct,
        "peak_vram_mib": peak_vram_mib,
        "val_bpb": val_bpb,
        "min_val_bpb": min_val_bpb if math.isfinite(min_val_bpb) else val_bpb,
        "heldout_bpb": heldout_bpb,
        "val_bpb_flat": val_bpb_flat,
        "val_bpb_doc_isolated": val_bpb_doc_isolated,
        "heldout_bpb_flat": heldout_bpb_flat,
        "heldout_bpb_doc_isolated": heldout_bpb_doc_isolated,
        "interventions": interventions,
        "diagnostics": diagnostics,
        "eval_history": eval_history,
        "checkpoint_dir": ckpt_dir,
        "sync_dir": sync_arm_dir,
    }
    metrics_path = os.path.join(ckpt_dir, "metrics.json")
    _atomic_json_save(metrics, metrics_path)
    maybe_sync("final")

    tps_disp = f"{steady_tps:,.1f}" if steady_tps is not None else "N/A"
    mfu_disp = f"{mfu_pct:.2f}%" if mfu_pct is not None else "N/A"
    print0(
        f"[DONE] {args.arm} seed={args.seed} | val_bpb={val_bpb:.6f} | heldout_bpb={heldout_bpb:.6f} | "
        f"steady_tps={tps_disp} | MFU={mfu_disp} | peak_VRAM={peak_vram_mib:.1f} MiB | wall_s={total_wall_s:.2f}"
    )

    compute_cleanup()
    return metrics


if __name__ == "__main__":
    main()
