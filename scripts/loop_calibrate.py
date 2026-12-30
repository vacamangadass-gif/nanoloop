"""
Phase 0 calibration runner for nanochat-loop.

Runs isolated single-GPU subprocesses of `scripts.loop_train` (default 32 steps)
across D8, D12, L2, and Read_v1 with `--use-flex-doc-mask` OFF vs ON (or a fast
CPU smoke pass via `--cpu-smoke`), parses each arm's `metrics.json`, computes
GPU model, peak VRAM, steady tok/s, MFU, FlexAttention overhead %, D12/D8
wall-clock & FLOPs ratios, and Phase 1A hours / Compute Unit estimates, then
writes `calibration_report.json` and prints a summary table.

Examples:
    python -m scripts.loop_calibrate --data-dir /content/nanochat_data --out-dir /content/nanochat_calibration
    python -m scripts.loop_calibrate --cpu-smoke
"""

from __future__ import annotations

import os
import re
import sys
import json
import math
import time
import argparse
import subprocess

import numpy as np
import torch

from nanochat.common import get_base_dir


CALIBRATION_ARMS = ["D8", "D12", "L2", "Read_v1"]
PHASE1A_ARMS = ["D8", "D12", "L2", "Read_v1", "VE_ctrl", "D8more"]


def estimate_cu_per_hour(gpu_name: str | None) -> float:
    """Auto-detect approximate Colab Compute Units per hour from GPU name."""
    name = (gpu_name or "").lower()
    if "h100" in name:
        return 15.0
    if "a100" in name:
        return 13.0
    if "l40" not in name and re.search(r"\bl4\b", name):
        return 2.73
    if re.search(r"\bt4\b", name):
        return 1.96
    return 13.0


def atomic_json_save(obj: dict, path: str) -> None:
    """Atomically write JSON with fsync and os.replace."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def create_cpu_smoke_dataset(data_dir: str, vocab_size: int = 512, seq_len: int = 64) -> str:
    """Generate a tiny deterministic uint16 synthetic dataset for --cpu-smoke runs."""
    os.makedirs(data_dir, exist_ok=True)
    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            if m.get("vocab_size") == vocab_size and m.get("dtype") == "uint16":
                return data_dir
        except Exception:
            pass

    rng = np.random.default_rng(1234)
    bos_id = 0

    def make_stream(n_tokens: int) -> np.ndarray:
        arr = rng.integers(1, vocab_size, size=n_tokens, dtype=np.uint16)
        # Insert BOS boundaries roughly every 16-48 tokens so doc masks & BOSSmearFix are exercised
        pos = 0
        while pos < n_tokens:
            arr[pos] = bos_id
            pos += int(rng.integers(16, max(17, seq_len // 2 + 16)))
        return arr

    train_tokens = 16384
    val_tokens = 2048
    heldout_tokens = 2048

    for name, count in [("train.bin", train_tokens), ("val.bin", val_tokens), ("heldout.bin", heldout_tokens)]:
        arr = make_stream(count)
        tmp = os.path.join(data_dir, name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(arr.tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(data_dir, name))

    token_bytes = torch.ones(vocab_size, dtype=torch.int32)
    token_bytes[bos_id] = 0
    tb_tmp = os.path.join(data_dir, "token_bytes.pt.tmp")
    torch.save(token_bytes, tb_tmp)
    os.replace(tb_tmp, os.path.join(data_dir, "token_bytes.pt"))

    manifest = {
        "format_version": 1,
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "bos_token_id": bos_id,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "heldout_tokens": heldout_tokens,
        "synthetic_smoke": True,
    }
    atomic_json_save(manifest, manifest_path)
    return data_dir


def resolve_rate(metrics: dict) -> float | None:
    """Safely obtain steady_tps (falling back to overall_tps if steady_tps is None/0)."""
    tps = metrics.get("steady_tps")
    if tps is None or tps <= 0:
        tps = metrics.get("overall_tps")
    if tps is None or tps <= 0:
        return None
    return float(tps)


def run_calibration_subprocess(
    arm: str,
    use_flex: bool,
    data_dir: str,
    sub_out_dir: str,
    args: argparse.Namespace,
    vocab_size: int,
    d_model: int,
    seq_len: int,
    total_batch_size: int,
    device_batch_tokens: int,
    max_steps: int,
    device_type: str,
) -> dict:
    """Execute one isolated subprocess of scripts.loop_train and return parsed metrics.json."""
    tokens = max_steps * total_batch_size
    cmd = [
        sys.executable,
        "-m",
        "scripts.loop_train",
        "--arm",
        arm,
        "--seed",
        str(args.seed),
        "--data-dir",
        data_dir,
        "--out-dir",
        sub_out_dir,
        "--d-model",
        str(d_model),
        "--seq-len",
        str(seq_len),
        "--vocab-size",
        str(vocab_size),
        "--tokens",
        str(tokens),
        "--total-batch-size",
        str(total_batch_size),
        "--device-batch-tokens",
        str(device_batch_tokens),
        "--window-pattern",
        args.window_pattern,
        "--eval-every",
        str(max_steps),
        "--save-every",
        "-1",
        "--keep-checkpoints",
        "1",
        "--max-steps",
        str(max_steps),
        "--no-resume",
        "--delete-opt-on-finish",
        "--device-type",
        device_type,
    ]
    if use_flex:
        cmd.append("--use-flex-doc-mask")
    if args.no_compile or args.cpu_smoke:
        cmd.append("--no-compile")
    if args.cpu_smoke:
        cmd.extend(["--eval-tokens", str(total_batch_size)])

    label = f"{arm} [flex={'ON' if use_flex else 'OFF'}]"
    print(f"\n=== Calibrating {label} (steps={max_steps}, d_model={d_model}, seq={seq_len}) ===")
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    wall = time.perf_counter() - t0

    metrics_path = os.path.join(sub_out_dir, arm, f"seed_{args.seed}", "metrics.json")
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Calibration metrics missing after {label}: {metrics_path}")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    metrics["subprocess_wall_s"] = wall
    return metrics


def build_report(
    records: list[dict],
    args: argparse.Namespace,
    device_type: str,
    d_model: int,
    seq_len: int,
    vocab_size: int,
) -> dict:
    """Compute calibration ratios, FlexAttention overhead, and Phase 1A CU estimates."""
    by_mode_arm: dict[tuple[bool, str], dict] = {}
    for rec in records:
        by_mode_arm[(bool(rec["use_flex_doc_mask"]), rec["arm"])] = rec

    gpu_model = records[0].get("gpu_name", device_type) if records else device_type
    cu_per_hour_explicit = args.cu_per_hour is not None
    cu_per_hour = float(args.cu_per_hour) if cu_per_hour_explicit else estimate_cu_per_hour(gpu_model)

    # FlexAttention overhead per arm (comparing flex OFF vs ON)
    flex_overhead: dict[str, float | None] = {}
    for arm in args.arms:
        off_rec = by_mode_arm.get((False, arm))
        on_rec = by_mode_arm.get((True, arm))
        if off_rec is not None and on_rec is not None:
            tps_off = resolve_rate(off_rec)
            tps_on = resolve_rate(on_rec)
            if tps_off is not None and tps_on is not None and tps_off > 0:
                flex_overhead[arm] = ((tps_off - tps_on) / tps_off) * 100.0
            else:
                flex_overhead[arm] = None

    valid_overheads = [v for v in flex_overhead.values() if v is not None]
    mean_flex_overhead_pct = sum(valid_overheads) / len(valid_overheads) if valid_overheads else None
    has_flex_on = any(bool(r["use_flex_doc_mask"]) for r in records)
    recommended_flex = bool(
        has_flex_on and (mean_flex_overhead_pct is None or mean_flex_overhead_pct <= 20.0)
    )

    # Pick reference mode (prefer flex ON if recommended and measured, else flex OFF)
    ref_flex = recommended_flex if (recommended_flex, "D8") in by_mode_arm else False
    d8_ref = by_mode_arm.get((ref_flex, "D8")) or by_mode_arm.get((False, "D8"))
    d12_ref = by_mode_arm.get((ref_flex, "D12")) or by_mode_arm.get((False, "D12"))

    d12_d8_flops_ratio = None
    d12_d8_wallclock_ratio = None
    d12_d8_tps_ratio = None
    if d8_ref is not None and d12_ref is not None:
        if d8_ref.get("flops_per_token", 0) > 0:
            d12_d8_flops_ratio = float(d12_ref["flops_per_token"]) / float(d8_ref["flops_per_token"])
        if d8_ref.get("train_s", 0) > 0:
            d12_d8_wallclock_ratio = float(d12_ref["train_s"]) / float(d8_ref["train_s"])
        tps8 = resolve_rate(d8_ref)
        tps12 = resolve_rate(d12_ref)
        if tps8 is not None and tps12 is not None and tps12 > 0:
            d12_d8_tps_ratio = tps8 / tps12

    # Estimate Phase 1A hours and Compute Units
    ratio_for_d8more = d12_d8_flops_ratio if d12_d8_flops_ratio is not None else 1.4375

    def proxy_tps(arm_name: str, prefer_flex: bool) -> float | None:
        proxy_arm = {"VE_ctrl": "L2", "D8more": "D8"}.get(arm_name, arm_name)
        rec = by_mode_arm.get((prefer_flex, proxy_arm)) or by_mode_arm.get((False, proxy_arm))
        if rec is None:
            return None
        return resolve_rate(rec)

    phase1a_estimates: dict[str, dict] = {}
    total_pure_hours = 0.0
    for arm_name in PHASE1A_ARMS:
        arm_tokens = (
            round(args.phase1_tokens * ratio_for_d8more)
            if arm_name == "D8more"
            else args.phase1_tokens
        )
        tps = proxy_tps(arm_name, ref_flex)
        if tps is not None and tps > 0:
            pure_hours = arm_tokens / tps / 3600.0
            total_hours = pure_hours * 1.15  # ~15% buffer for compile, eval, and checkpoint sync
            cu_pure = pure_hours * cu_per_hour
            cu_est = total_hours * cu_per_hour
            total_pure_hours += pure_hours
        else:
            pure_hours = None
            total_hours = None
            cu_pure = None
            cu_est = None
        phase1a_estimates[arm_name] = {
            "tokens": arm_tokens,
            "assumed_steady_tps": tps,
            "pure_train_hours": pure_hours,
            "estimated_total_hours": total_hours,
            "estimated_cu_pure": cu_pure,
            "estimated_cu_with_overhead": cu_est,
        }

    total_est_hours = total_pure_hours * 1.15 if total_pure_hours > 0 else None
    total_est_cu = (total_est_hours * cu_per_hour) if total_est_hours is not None else None

    summary_rows = []
    for rec in records:
        summary_rows.append({
            "arm": rec["arm"],
            "use_flex_doc_mask": bool(rec["use_flex_doc_mask"]),
            "params": rec.get("params"),
            "flops_per_token": rec.get("flops_per_token"),
            "peak_vram_mib": rec.get("peak_vram_mib"),
            "steady_tps": rec.get("steady_tps"),
            "overall_tps": rec.get("overall_tps"),
            "mfu_pct": rec.get("mfu_pct"),
            "train_s": rec.get("train_s"),
            "wall_s": rec.get("wall_s"),
            "val_bpb": rec.get("val_bpb"),
        })

    return {
        "gpu_model": gpu_model,
        "device_type": device_type,
        "cpu_smoke": bool(args.cpu_smoke),
        "d_model": d_model,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "phase1_tokens": args.phase1_tokens,
        "cu_per_hour": cu_per_hour,
        "cu_per_hour_source": "explicit" if cu_per_hour_explicit else "auto",
        "runs": summary_rows,
        "flex_attention_overhead_pct": flex_overhead,
        "mean_flex_overhead_pct": mean_flex_overhead_pct,
        "recommended_use_flex_doc_mask": recommended_flex,
        "d12_d8_flops_ratio": d12_d8_flops_ratio,
        "d12_d8_wallclock_ratio": d12_d8_wallclock_ratio,
        "d12_d8_steady_tps_ratio": d12_d8_tps_ratio,
        "phase1a_estimates": phase1a_estimates,
        "phase1a_total_pure_hours": total_pure_hours if total_pure_hours > 0 else None,
        "phase1a_total_estimated_hours": total_est_hours,
        "phase1a_total_estimated_cu": total_est_cu,
    }


def print_report(report: dict) -> None:
    """Print a clean human-readable calibration summary table."""
    print("\n" + "=" * 96)
    print(f"Phase 0 Calibration Report | GPU/Device: {report['gpu_model']} | d_model={report['d_model']} | seq={report['seq_len']}")
    print("=" * 96)
    header = (
        f"{'Arm':<10} {'Flex':<5} {'Params':>11} {'FLOPs/tok':>12} "
        f"{'VRAM(MiB)':>10} {'Steady tok/s':>13} {'MFU%':>7} {'Train(s)':>9}"
    )
    print(header)
    print("-" * 96)
    for r in report["runs"]:
        tps = r["steady_tps"] if r["steady_tps"] is not None else r.get("overall_tps")
        tps_str = f"{tps:,.0f}" if isinstance(tps, (int, float)) else "N/A"
        vram_str = f"{r['peak_vram_mib']:.1f}" if isinstance(r.get("peak_vram_mib"), (int, float)) else "N/A"
        mfu_str = f"{r['mfu_pct']:.2f}" if isinstance(r.get("mfu_pct"), (int, float)) else "N/A"
        train_str = f"{r['train_s']:.2f}" if isinstance(r.get("train_s"), (int, float)) else "N/A"
        print(
            f"{r['arm']:<10} {('ON' if r['use_flex_doc_mask'] else 'OFF'):<5} "
            f"{(r['params'] or 0):>11,} {(r['flops_per_token'] or 0):>12,} "
            f"{vram_str:>10} {tps_str:>13} {mfu_str:>7} {train_str:>9}"
        )

    print("-" * 96)
    if report["d12_d8_flops_ratio"] is not None:
        print(f"D12/D8 FLOPs ratio:      {report['d12_d8_flops_ratio']:.4f}x")
    if report["d12_d8_wallclock_ratio"] is not None:
        print(f"D12/D8 train_s ratio:    {report['d12_d8_wallclock_ratio']:.4f}x")
    if report["d12_d8_steady_tps_ratio"] is not None:
        print(f"D8/D12 steady tok/s:     {report['d12_d8_steady_tps_ratio']:.4f}x")
    if report["flex_attention_overhead_pct"]:
        parts = [
            f"{k}: {v:+.2f}%" if v is not None else f"{k}: N/A"
            for k, v in report["flex_attention_overhead_pct"].items()
        ]
        mean_str = (
            f"{report['mean_flex_overhead_pct']:+.2f}%"
            if report["mean_flex_overhead_pct"] is not None
            else "N/A"
        )
        print(f"FlexAttention overhead:  {', '.join(parts)} (mean {mean_str})")
    print(f"Recommended FlexDocMask: {report['recommended_use_flex_doc_mask']}")

    print("\nEstimated Phase 1A Budget (500M nominal tokens/arm, D8more scaled by D12/D8 FLOPs, @ "
          f"{report['cu_per_hour']:.2f} CU/hr):")
    for arm, est in report["phase1a_estimates"].items():
        hrs = est["estimated_total_hours"]
        cu = est["estimated_cu_with_overhead"]
        hrs_s = f"{hrs:.2f}h" if hrs is not None else "N/A"
        cu_s = f"{cu:.1f} CU" if cu is not None else "N/A"
        tps_s = f"{est['assumed_steady_tps']:,.0f} tok/s" if est["assumed_steady_tps"] else "N/A"
        print(f"  {arm:<8}: {est['tokens']:>11,} tok | {tps_s:>15} | est {hrs_s:>6} | {cu_s}")

    if report["phase1a_total_estimated_hours"] is not None:
        print(
            f"  TOTAL Phase 1A (6 arms, 1 seed, incl. 15% overhead): "
            f"{report['phase1a_total_estimated_hours']:.2f} hrs | "
            f"{report['phase1a_total_estimated_cu']:.1f} CU"
        )
    print("=" * 96 + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 calibration runner for nanochat-loop")
    parser.add_argument("--data-dir", type=str, default=None, help="Prepared loop_prep dataset directory")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(get_base_dir(), "loop_calibration"),
        help="Output directory for calibration runs and calibration_report.json",
    )
    parser.add_argument("--arms", nargs="+", default=list(CALIBRATION_ARMS), help="Arms to calibrate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=None, help="Model width (default: 384 normal, 128 --cpu-smoke)")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length (default: 512 normal, 64 --cpu-smoke)")
    parser.add_argument("--vocab-size", type=int, default=None, help="Vocab size (defaults to manifest.json)")
    parser.add_argument("--total-batch-size", type=int, default=None)
    parser.add_argument("--device-batch-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Steps per calibration run (default: 32 normal, 2 --cpu-smoke)")
    parser.add_argument("--phase1-tokens", type=int, default=500_000_000, help="Nominal Phase 1A token budget per arm")
    parser.add_argument(
        "--cu-per-hour",
        type=float,
        default=None,
        help="Colab Compute Units per hour (default: auto-detected from GPU name: L4=2.73, A100=13.0, H100=15.0, T4=1.96, fallback=13.0)",
    )
    parser.add_argument("--window-pattern", type=str, default="L")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true", help="Fast CPU smoke calibration for CI")
    parser.add_argument(
        "--flex-modes",
        nargs="+",
        choices=["off", "on"],
        default=None,
        help="FlexAttention modes to benchmark (default: off on in CUDA mode, off in --cpu-smoke)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    device_type = "cpu" if args.cpu_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    d_model = args.d_model if args.d_model is not None else (128 if args.cpu_smoke else 384)
    seq_len = args.seq_len if args.seq_len is not None else (64 if args.cpu_smoke else 512)
    total_batch_size = args.total_batch_size if args.total_batch_size is not None else (512 if args.cpu_smoke else 32768)
    device_batch_tokens = args.device_batch_tokens if args.device_batch_tokens is not None else (512 if args.cpu_smoke else 32768)
    max_steps = args.max_steps if args.max_steps is not None else (2 if args.cpu_smoke else 32)

    if args.data_dir is not None:
        data_dir = os.path.abspath(args.data_dir)
    else:
        default_dir = os.path.join(get_base_dir(), "loop_data")
        if args.cpu_smoke and not os.path.isfile(os.path.join(default_dir, "manifest.json")):
            data_dir = create_cpu_smoke_dataset(
                os.path.join(out_dir, "_smoke_data"),
                vocab_size=args.vocab_size or 512,
                seq_len=seq_len,
            )
        else:
            data_dir = default_dir

    manifest_path = os.path.join(data_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        if args.cpu_smoke:
            data_dir = create_cpu_smoke_dataset(
                os.path.join(out_dir, "_smoke_data"),
                vocab_size=args.vocab_size or 512,
                seq_len=seq_len,
            )
            manifest_path = os.path.join(data_dir, "manifest.json")
        else:
            raise FileNotFoundError(
                f"Dataset manifest not found at {manifest_path}. Run `python -m scripts.loop_prep --data-dir {data_dir}` first."
            )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    vocab_size = args.vocab_size if args.vocab_size is not None else int(manifest["vocab_size"])

    if args.flex_modes is not None:
        flex_modes = [m == "on" for m in args.flex_modes]
    else:
        flex_modes = [False, True] if device_type == "cuda" else [False]

    records: list[dict] = []
    for use_flex in flex_modes:
        sub_out_dir = os.path.join(out_dir, f"flex_{'on' if use_flex else 'off'}")
        for arm in args.arms:
            rec = run_calibration_subprocess(
                arm=arm,
                use_flex=use_flex,
                data_dir=data_dir,
                sub_out_dir=sub_out_dir,
                args=args,
                vocab_size=vocab_size,
                d_model=d_model,
                seq_len=seq_len,
                total_batch_size=total_batch_size,
                device_batch_tokens=device_batch_tokens,
                max_steps=max_steps,
                device_type=device_type,
            )
            records.append(rec)

    report = build_report(records, args, device_type, d_model, seq_len, vocab_size)
    report_path = os.path.join(out_dir, "calibration_report.json")
    atomic_json_save(report, report_path)
    print_report(report)
    print(f"Saved calibration report to: {report_path}")
    return report


if __name__ == "__main__":
    main()
