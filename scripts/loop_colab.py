"""
Shared Google Colab launcher, Drive sync, GPU VRAM batch-size selection,
and Phase 0 calibration reuse helpers for nanochat-loop v2.

Designed to be imported independently by Cells 3, 4, and 5 of
`notebooks/nanochat_loop_A100_v2.ipynb` (surviving Colab kernel restarts)
and by `scripts/loop_train.py` for mid-arm periodic Drive checkpoint sync.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable


DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/nanochat_loop_v2")
DEFAULT_DATA_DIR = Path("/content/nanochat_data")
DEFAULT_CALIB_DIR = Path("/content/nanochat_calibration")


def ensure_colab_env() -> None:
    """Ensure standard Colab environment defaults survive kernel restarts."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NANOCHAT_BASE_DIR", "/content/nanochat_cache")

_COPY_CHUNK_BYTES = 4 * 1024 * 1024
_CKPT_PREFIXES = ("model_", "meta_", "optim_", "step_")
_MODEL_STEP_RE = re.compile(r"^model_(\d{6})\.pt$")
_META_STEP_RE = re.compile(r"^meta_(\d{6})\.json$")
_OPTIM_STEP_RE = re.compile(r"^optim_(\d{6})_rank\d+\.pt$")
_GENERIC_STEP_RE = re.compile(r"^step_(\d+)\.pt$")


def atomic_sync_file(src: str | Path, dst: str | Path) -> None:
    """Atomically copy `src` to `dst` using a `.tmp` staging file and `os.replace`."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    try:
        with open(src_path, "rb") as fsrc, open(tmp_path, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=_COPY_CHUNK_BYTES)
            fdst.flush()
            try:
                os.fsync(fdst.fileno())
            except OSError:
                # Some FUSE/virtual filesystems do not support fsync cleanly.
                pass
        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _sync_sort_key(filename: str) -> tuple[int, str]:
    """Order copies so large tensor files land before meta_*.json and metrics.json last."""
    if filename == "metrics.json":
        return (3, filename)
    if filename.startswith("meta_"):
        return (2, filename)
    if filename.startswith(("model_", "optim_", "step_")):
        return (0, filename)
    return (1, filename)


def _extract_ckpt_step(filename: str) -> tuple[str, int] | None:
    """Return (group, step) for recognized checkpoint filenames, else None."""
    for pat in (_MODEL_STEP_RE, _META_STEP_RE, _OPTIM_STEP_RE):
        m = pat.match(filename)
        if m is not None:
            return ("nanochat", int(m.group(1)))
    m = _GENERIC_STEP_RE.match(filename)
    if m is not None:
        return ("step", int(m.group(1)))
    return None


def prune_synced_checkpoints(
    sync_dir: str | Path,
    keep_checkpoints: int = 2,
    local_names: set[str] | None = None,
) -> int:
    """
    Prune stale `.tmp` and older checkpoint files in `sync_dir`, always preserving `metrics.json`.

    When `local_names` is provided, checkpoint files removed locally (including pruned
    older steps or deleted `optim_*.pt` from `--delete-opt-on-finish`) are also removed.
    When `keep_checkpoints > 0`, at most `keep_checkpoints` latest checkpoint steps are kept.
    """
    sync_path = Path(sync_dir)
    if not sync_path.is_dir():
        return 0

    removed = 0
    for dp in list(sync_path.iterdir()):
        if not dp.is_file():
            continue
        if dp.name.endswith(".tmp"):
            try:
                dp.unlink()
                removed += 1
            except OSError:
                pass
            continue
        if dp.name == "metrics.json":
            continue
        if local_names is not None and dp.name not in local_names:
            if dp.name.startswith(_CKPT_PREFIXES):
                try:
                    dp.unlink()
                    removed += 1
                except OSError:
                    pass

    if keep_checkpoints > 0:
        nanochat_steps: dict[int, list[Path]] = {}
        generic_steps: dict[int, list[Path]] = {}
        for dp in sync_path.iterdir():
            if not dp.is_file() or dp.name == "metrics.json":
                continue
            parsed = _extract_ckpt_step(dp.name)
            if parsed is None:
                continue
            group, step = parsed
            target = nanochat_steps if group == "nanochat" else generic_steps
            target.setdefault(step, []).append(dp)

        for step_map in (nanochat_steps, generic_steps):
            sorted_steps = sorted(step_map.keys())
            if len(sorted_steps) > keep_checkpoints:
                for old_step in sorted_steps[:-keep_checkpoints]:
                    for fp in step_map[old_step]:
                        try:
                            fp.unlink()
                            removed += 1
                        except OSError:
                            pass

    return removed


def sync_checkpoint_dir(
    local_dir: str | Path,
    sync_dir: str | Path,
    keep_checkpoints: int = 2,
    synced_cache: dict[str, tuple[int, int]] | None = None,
    mirror_deletions: bool = True,
) -> dict:
    """
    Atomically sync `local_dir` -> `sync_dir` (copy-first, prune-after).

    - Copies large weight/optimizer checkpoints before `meta_*.json` and `metrics.json` last.
    - Uses optional `synced_cache` (`filename -> (size, mtime_ns)`) to avoid re-copying
      unchanged checkpoint files during periodic mid-arm syncs.
    - Prunes older checkpoints in `sync_dir` only after all copies succeed, always preserving
      `metrics.json`.
    """
    local_path = Path(local_dir)
    sync_path = Path(sync_dir)
    if not local_path.is_dir():
        return {"copied": [], "skipped": [], "pruned": 0}
    if local_path.resolve() == sync_path.resolve():
        return {"copied": [], "skipped": [], "pruned": 0}

    sync_path.mkdir(parents=True, exist_ok=True)
    local_files = sorted(
        (p for p in local_path.iterdir() if p.is_file() and not p.name.endswith(".tmp")),
        key=lambda p: _sync_sort_key(p.name),
    )
    if not local_files:
        # Never mirror deletions from an empty local dir onto existing Drive checkpoints.
        return {"copied": [], "skipped": [], "pruned": 0}
    local_names = {p.name for p in local_files}

    copied: list[str] = []
    skipped: list[str] = []
    for src in local_files:
        dst = sync_path / src.name
        st = src.stat()
        sig = (st.st_size, st.st_mtime_ns)
        if (
            synced_cache is not None
            and synced_cache.get(src.name) == sig
            and dst.is_file()
            and dst.stat().st_size == st.st_size
        ):
            skipped.append(src.name)
            continue
        atomic_sync_file(src, dst)
        copied.append(src.name)
        if synced_cache is not None:
            synced_cache[src.name] = sig

    pruned = prune_synced_checkpoints(
        sync_path,
        keep_checkpoints=keep_checkpoints,
        local_names=local_names if mirror_deletions else None,
    )
    if synced_cache is not None:
        for stale in list(synced_cache.keys()):
            if stale not in local_names:
                synced_cache.pop(stale, None)

    return {"copied": copied, "skipped": skipped, "pruned": pruned}


def sync_dir_to_drive(
    local_dir: str | Path,
    drive_dir: str | Path,
    keep_checkpoints: int = 2,
) -> dict:
    """Notebook convenience wrapper for atomic Drive sync + checkpoint pruning."""
    return sync_checkpoint_dir(
        local_dir=local_dir,
        sync_dir=drive_dir,
        keep_checkpoints=keep_checkpoints,
        synced_cache=None,
        mirror_deletions=True,
    )


def _is_completed_sync_up_to_date(local_dir: Path, drive_dir: Path) -> bool:
    """Return True when `drive_dir` already matches a completed `local_dir` (no stale ckpts)."""
    local_metrics = local_dir / "metrics.json"
    drive_metrics = drive_dir / "metrics.json"
    if not (local_metrics.is_file() and drive_metrics.is_file()):
        return False
    try:
        local_bytes = local_metrics.read_bytes()
        if local_bytes != drive_metrics.read_bytes():
            return False
        if json.loads(local_bytes.decode("utf-8")).get("completed") is not True:
            return False
        local_files = [p for p in local_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp")]
        if not local_files:
            return False
        local_names = {p.name for p in local_files}
        for src in local_files:
            dst = drive_dir / src.name
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                return False
        for dp in drive_dir.iterdir():
            if not dp.is_file():
                continue
            if dp.name.endswith(".tmp"):
                return False
            if dp.name not in local_names and dp.name.startswith(_CKPT_PREFIXES):
                return False
        return True
    except Exception:
        return False


def restore_dir_from_drive(drive_dir: str | Path, local_dir: str | Path) -> list[str]:
    """Restore missing non-`.tmp` checkpoint/metrics files from Drive to local disk."""
    drive_path = Path(drive_dir)
    local_path = Path(local_dir)
    if not drive_path.is_dir():
        return []
    local_path.mkdir(parents=True, exist_ok=True)
    restored: list[str] = []
    for dp in sorted(drive_path.iterdir(), key=lambda p: _sync_sort_key(p.name)):
        if dp.is_file() and not dp.name.endswith(".tmp"):
            dst = local_path / dp.name
            if not dst.exists():
                atomic_sync_file(dp, dst)
                restored.append(dp.name)
    return restored


def is_arm_completed(local_dir: str | Path, drive_dir: str | Path) -> dict | None:
    """Return parsed `metrics.json` if arm is completed locally or on Drive, else None."""
    local_path = Path(local_dir)
    drive_path = Path(drive_dir)
    for candidate in (local_path / "metrics.json", drive_path / "metrics.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if data.get("completed") is True:
                    if not (local_path / "metrics.json").is_file():
                        atomic_sync_file(candidate, local_path / "metrics.json")
                    return data
            except Exception:
                pass
    return None


def slugify_gpu_name(gpu_name: str | None) -> str:
    """Normalize a GPU name into a safe filesystem slug (e.g. 'NVIDIA L4' -> 'nvidia_l4')."""
    raw = (gpu_name or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug or "unknown_gpu"


def detect_gpu_info() -> tuple[str, float | None]:
    """Return `(gpu_name, total_vram_gib)` for GPU 0, or `('CPU', None)` if CUDA is unavailable."""
    try:
        import torch
    except ImportError:
        return "CPU", None
    if not torch.cuda.is_available():
        return "CPU", None
    props = torch.cuda.get_device_properties(0)
    return str(torch.cuda.get_device_name(0)), float(props.total_memory) / float(1024**3)


def max_seq_len_from_schedule(seq_len: int, seq_schedule: str = "") -> int:
    """Return the maximum sequence length across `seq_len` and optional `--seq-schedule`."""
    max_seq = int(seq_len)
    s = (seq_schedule or "").strip()
    if not s:
        return max_seq
    for item in s.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        seq_str, _ = item.split(":", 1)
        seq_val = int(seq_str.strip())
        if seq_val > max_seq:
            max_seq = seq_val
    return max_seq


def recommend_device_batch_tokens(
    total_batch_size: int,
    d_model: int,
    max_seq_len: int,
    vram_gib: float | None = None,
) -> int:
    """
    Choose an OOM-safe `device_batch_tokens` based on GPU VRAM, `d_model`, and `max_seq_len`,
    preserving `total_batch_size` via gradient accumulation.

    Guarantees `total_batch_size % result == 0` and `result % max_seq_len == 0`
    (assuming `total_batch_size % max_seq_len == 0`).
    """
    if total_batch_size <= 0 or max_seq_len <= 0:
        raise ValueError(f"total_batch_size ({total_batch_size}) and max_seq_len ({max_seq_len}) must be > 0")
    if total_batch_size % max_seq_len != 0:
        raise ValueError(f"total_batch_size ({total_batch_size}) must be divisible by max_seq_len ({max_seq_len})")

    if vram_gib is None:
        _, vram_gib = detect_gpu_info()

    if vram_gib is None or vram_gib >= 32.0:
        # CPU fallback or high-VRAM GPUs (A100 40/80GB, H100 80GB, L40S/4090 48GB)
        target = total_batch_size
    elif vram_gib >= 20.0:
        # 22.5-24 GiB class (Colab L4, RTX 3090/4090 24GB, A10G)
        if max_seq_len >= 2048 or d_model >= 512:
            target = min(total_batch_size, 16384)
        else:
            target = min(total_batch_size, 32768)
    elif vram_gib >= 12.0:
        # 15-16 GiB class (Colab T4, V100)
        if max_seq_len >= 2048 or d_model >= 512:
            target = min(total_batch_size, 8192)
        else:
            target = min(total_batch_size, 16384)
    else:
        # <= 12 GiB class (laptop/consumer GPUs)
        if max_seq_len >= 2048 or d_model >= 512:
            target = min(total_batch_size, 4096)
        else:
            target = min(total_batch_size, 8192)

    # Pick largest valid candidate <= target dividing total_batch_size and divisible by max_seq_len
    cand = total_batch_size
    while cand > target and cand // 2 >= max_seq_len and (cand // 2) % max_seq_len == 0 and total_batch_size % (cand // 2) == 0:
        cand //= 2
    if cand <= target:
        return cand

    # General fallback for non-power-of-two batch sizes
    best = max_seq_len
    for mult in range(1, total_batch_size // max_seq_len + 1):
        val = mult * max_seq_len
        if val > target:
            break
        if total_batch_size % val == 0:
            best = val
    return best


def load_recommended_flex_mask(
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    calib_dir: str | Path = DEFAULT_CALIB_DIR,
    default: bool = True,
) -> bool:
    """Load `recommended_use_flex_doc_mask` from Drive or local calibration report."""
    for candidate in (Path(drive_root) / "calibration_report.json", Path(calib_dir) / "calibration_report.json"):
        if candidate.is_file():
            try:
                report = json.loads(candidate.read_text(encoding="utf-8"))
                return bool(report.get("recommended_use_flex_doc_mask", default))
            except Exception:
                pass
    return default


def run_or_load_calibration(
    data_dir: str | Path,
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    calib_dir: str | Path = DEFAULT_CALIB_DIR,
    d_model: int = 384,
    seq_len: int = 512,
    vocab_size: int = 8192,
    phase1_tokens: int = 500_000_000,
    total_batch_size: int = 32768,
    device_batch_tokens: int | None = None,
    cu_per_hour: float | None = None,
    force_recalibrate: bool = False,
    current_gpu: str | None = None,
    vram_gib: float | None = None,
    runner: Callable[[list[str]], object] | None = None,
) -> dict:
    """
    Smart Phase 0 calibration loader/runner for Notebook Cell 3.

    - Reuses `<drive_root>/calibration_report.json` when it matches `current_gpu`
      and `(d_model, seq_len, vocab_size)` (unless `force_recalibrate=True`).
    - When the GPU changes (e.g., L4 -> A100), preserves the previous report as
      `calibration_report_<prev_gpu_slug>.json` before re-calibrating.
    - Passes VRAM-aware `--device-batch-tokens` and leaves `--cu-per-hour` to
      `scripts.loop_calibrate` GPU auto-detection unless explicitly supplied.
    """
    drive_root_path = Path(drive_root)
    calib_dir_path = Path(calib_dir)
    drive_root_path.mkdir(parents=True, exist_ok=True)
    calib_dir_path.mkdir(parents=True, exist_ok=True)

    detected_gpu, detected_vram = detect_gpu_info()
    if current_gpu is None:
        current_gpu = detected_gpu
    if vram_gib is None:
        vram_gib = detected_vram

    drive_report = drive_root_path / "calibration_report.json"
    local_report = calib_dir_path / "calibration_report.json"

    existing: dict | None = None
    if drive_report.is_file():
        try:
            existing = json.loads(drive_report.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Warning: existing {drive_report} is unreadable ({exc}); re-calibrating.")
            existing = None

    if existing is not None and not force_recalibrate:
        same_gpu = existing.get("gpu_model") == current_gpu
        same_shape = (
            existing.get("d_model") == d_model
            and existing.get("seq_len") == seq_len
            and existing.get("vocab_size") == vocab_size
            and existing.get("phase1_tokens") == phase1_tokens
        )
        existing_cu = existing.get("cu_per_hour")
        same_cu = (
            cu_per_hour is None
            or (
                isinstance(existing_cu, (int, float))
                and math.isclose(float(existing_cu), float(cu_per_hour), rel_tol=1e-6, abs_tol=1e-6)
            )
        )
        if same_gpu and same_shape and same_cu:
            print(
                f"[REUSE] Loaded existing calibration_report.json for GPU '{current_gpu}' "
                f"(d={d_model}, seq={seq_len}, V={vocab_size}, tokens={phase1_tokens:,}). "
                "Set FORCE_RECALIBRATE=True to re-run."
            )
            if not local_report.is_file():
                try:
                    atomic_sync_file(drive_report, local_report)
                except OSError:
                    pass
            return existing

    # Preserve previous GPU's report before overwriting when GPU changed
    if existing is not None and drive_report.is_file():
        prev_gpu = existing.get("gpu_model")
        if prev_gpu and prev_gpu != current_gpu:
            archive_path = drive_root_path / f"calibration_report_{slugify_gpu_name(str(prev_gpu))}.json"
            atomic_sync_file(drive_report, archive_path)
            print(
                f"GPU changed ('{prev_gpu}' -> '{current_gpu}'); archived previous calibration report to {archive_path}"
            )

    eff_dev_batch = (
        int(device_batch_tokens)
        if device_batch_tokens is not None
        else recommend_device_batch_tokens(total_batch_size, d_model, seq_len, vram_gib=vram_gib)
    )
    grad_accum = total_batch_size // eff_dev_batch
    vram_str = f"{vram_gib:.1f} GiB" if vram_gib is not None else "N/A"
    print(
        f"Running Phase 0 calibration on '{current_gpu}' (VRAM={vram_str}, "
        f"total_batch={total_batch_size}, device_batch={eff_dev_batch}, grad_accum={grad_accum})..."
    )

    cal_cmd = [
        sys.executable,
        "-m",
        "scripts.loop_calibrate",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(calib_dir_path),
        "--d-model",
        str(d_model),
        "--seq-len",
        str(seq_len),
        "--vocab-size",
        str(vocab_size),
        "--total-batch-size",
        str(total_batch_size),
        "--device-batch-tokens",
        str(eff_dev_batch),
        "--phase1-tokens",
        str(phase1_tokens),
    ]
    if cu_per_hour is not None:
        cal_cmd.extend(["--cu-per-hour", str(cu_per_hour)])

    if runner is not None:
        runner(cal_cmd)
    else:
        subprocess.run(cal_cmd, check=True)

    calib_report = json.loads(local_report.read_text(encoding="utf-8"))
    atomic_sync_file(local_report, drive_report)
    return calib_report


def run_arm_suite(
    arms,
    seeds,
    local_out: str | Path,
    drive_out: str | Path,
    d_model: int,
    seq_len: int,
    tokens: int,
    use_flex: bool,
    vocab_size: int = 8192,
    seq_schedule: str = "",
    total_batch_size: int = 32768,
    device_batch_tokens: int | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    eval_every: int = 250,
    save_every: int = 250,
    keep_checkpoints: int = 2,
    extra_args: list[str] | None = None,
    runner: Callable[[list[str]], object] | None = None,
) -> list[dict]:
    """
    Run a sweep of arms x seeds in isolated `scripts.loop_train` subprocesses.

    - Skips completed arms (`metrics.json["completed"] == True`).
    - Restores existing checkpoints from Drive before launching.
    - Auto-adapts `device_batch_tokens` by GPU VRAM + `(d_model, max_seq_len)` unless explicitly set.
    - Passes `--sync-dir <drive_out>` for mid-arm periodic Drive checkpoint sync and keeps
      `finally: sync_dir_to_drive(...)` as belt-and-suspenders.
    """
    local_out_path = Path(local_out)
    drive_out_path = Path(drive_out)
    eff_max_seq = max_seq_len_from_schedule(seq_len, seq_schedule)

    gpu_name, vram_gib = detect_gpu_info()
    if device_batch_tokens is None:
        eff_device_batch_tokens = recommend_device_batch_tokens(
            total_batch_size=total_batch_size,
            d_model=d_model,
            max_seq_len=eff_max_seq,
            vram_gib=vram_gib,
        )
    else:
        eff_device_batch_tokens = int(device_batch_tokens)

    grad_accum = total_batch_size // eff_device_batch_tokens
    vram_str = f"{vram_gib:.1f} GiB" if vram_gib is not None else "N/A"
    print(
        f"[Suite] GPU='{gpu_name}' (VRAM={vram_str}) | d={d_model} | max_seq={eff_max_seq} | "
        f"total_batch={total_batch_size} | device_batch={eff_device_batch_tokens} (grad_accum={grad_accum})"
    )

    results: list[dict] = []
    for seed in seeds:
        for arm in arms:
            local_arm_dir = local_out_path / arm / f"seed_{seed}"
            drive_arm_dir = drive_out_path / arm / f"seed_{seed}"
            done = is_arm_completed(local_arm_dir, drive_arm_dir)
            if done is not None:
                _val = done.get("val_bpb")
                _val_s = f"{_val:.6f}" if isinstance(_val, (int, float)) else str(_val)
                print(f"[SKIP] {arm} seed={seed} already completed (val_bpb={_val_s})")
                results.append(done)
                continue

            restore_dir_from_drive(drive_arm_dir, local_arm_dir)
            cmd = [
                sys.executable,
                "-m",
                "scripts.loop_train",
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(local_out_path),
                "--sync-dir",
                str(drive_out_path),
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
                str(eff_device_batch_tokens),
                "--eval-every",
                str(eval_every),
                "--save-every",
                str(save_every),
                "--keep-checkpoints",
                str(keep_checkpoints),
                "--delete-opt-on-finish",
            ]
            if seq_schedule:
                cmd.extend(["--seq-schedule", seq_schedule])
            if use_flex:
                cmd.append("--use-flex-doc-mask")
            if extra_args:
                cmd.extend(extra_args)

            print(
                f"\n>>> Launching {arm} (seed={seed}, d={d_model}, tokens={tokens:,}, "
                f"dev_batch={eff_device_batch_tokens}, flex={use_flex}) <<<"
            )
            succeeded = False
            try:
                if runner is not None:
                    runner(cmd)
                else:
                    subprocess.run(cmd, check=True)
                succeeded = True
            finally:
                try:
                    if not (succeeded and _is_completed_sync_up_to_date(local_arm_dir, drive_arm_dir)):
                        sync_dir_to_drive(local_arm_dir, drive_arm_dir, keep_checkpoints=keep_checkpoints)
                except Exception as exc:
                    print(f"WARNING: final fallback sync failed for {arm} seed={seed}: {exc}")

            metrics_file = local_arm_dir / "metrics.json"
            if not metrics_file.is_file():
                metrics_file = drive_arm_dir / "metrics.json"
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            results.append(metrics)
    return results


def summarize_diagnostics(results: list[dict]):
    """Build a summary pandas DataFrame of Per-Loop Logit Lens & state diagnostics."""
    import pandas as pd

    rows = []
    for r in results:
        d = r.get("diagnostics") or {}
        if d:
            rows.append({
                "arm": r["arm"],
                "seed": r["seed"],
                "val_bpb": r.get("val_bpb"),
                "heldout_bpb": r.get("heldout_bpb"),
                "bpb_pass1": d.get("bpb_pass1"),
                "bpb_pass2": d.get("bpb_pass2"),
                "top1_flip_rate": d.get("top1_flip_rate"),
                "wrong_to_right": d.get("wrong_to_right"),
                "right_to_wrong": d.get("right_to_wrong"),
                "mean_delta_p": d.get("mean_delta_p"),
                "kl_p2_p1": d.get("kl_p2_p1"),
                "cos_h_p1_p2": d.get("cos_h_p1_p2"),
                "rel_drift_h_p1_p2": d.get("rel_drift_h_p1_p2"),
                "read_weights_mean": d.get("read_weights_mean"),
                "pass2_alpha": d.get("pass2_alpha"),
            })
    return pd.DataFrame(rows)
