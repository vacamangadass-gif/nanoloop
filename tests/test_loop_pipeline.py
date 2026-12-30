"""
CPU unit tests for the nanochat-loop v2 pipeline & Colab robustness layer:
  - Atomic periodic checkpoint sync (`--sync-dir`), pruning, metrics preservation,
    transient I/O resilience, and mid-arm preemption resume
  - GPU-aware CU/hr auto-detection and explicit override in `scripts/loop_calibrate.py`
  - VRAM-aware `device_batch_tokens` adaptation preserving `total_batch_size`
  - Smart Phase 0 calibration reuse & GPU-switch archival in `scripts/loop_colab.py`
  - Valid notebook JSON syntax & Cell 5 standalone post-restart execution

Run:
    CUDA_VISIBLE_DEVICES="" pytest -v tests/test_loop_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
import pytest
import torch

from scripts import loop_calibrate, loop_colab, loop_train


REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "nanochat_loop_A100_v2.ipynb"


# -----------------------------------------------------------------------------
# 1. GPU-Aware CU/hr Auto-Detection & Override
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gpu_name", "expected_cu"),
    [
        ("NVIDIA L4", 2.73),
        ("Tesla T4", 1.96),
        ("NVIDIA A100-SXM4-40GB", 13.0),
        ("NVIDIA A100-SXM4-80GB", 13.0),
        ("NVIDIA H100 80GB HBM3", 15.0),
        ("NVIDIA L40S", 13.0),
        ("NVIDIA GeForce RTX 4090", 13.0),
        ("CPU", 13.0),
        ("", 13.0),
    ],
)
def test_cu_per_hour_auto_detection(gpu_name, expected_cu):
    assert loop_calibrate.estimate_cu_per_hour(gpu_name) == pytest.approx(expected_cu)


def test_calibrate_build_report_cu_auto_and_explicit():
    dummy_records = [
        {
            "arm": "D8",
            "use_flex_doc_mask": False,
            "gpu_name": "NVIDIA L4",
            "params": 1000,
            "flops_per_token": 100,
            "peak_vram_mib": 4000.0,
            "steady_tps": 50000.0,
            "overall_tps": 48000.0,
            "mfu_pct": 25.0,
            "train_s": 10.0,
            "wall_s": 12.0,
            "val_bpb": 1.5,
        },
        {
            "arm": "D12",
            "use_flex_doc_mask": False,
            "gpu_name": "NVIDIA L4",
            "params": 1500,
            "flops_per_token": 140,
            "peak_vram_mib": 5000.0,
            "steady_tps": 35000.0,
            "overall_tps": 33000.0,
            "mfu_pct": 24.0,
            "train_s": 14.0,
            "wall_s": 16.0,
            "val_bpb": 1.4,
        },
    ]

    args_auto = argparse.Namespace(
        arms=["D8", "D12"],
        phase1_tokens=500_000_000,
        cu_per_hour=None,
        cpu_smoke=False,
    )
    rep_auto = loop_calibrate.build_report(dummy_records, args_auto, "cuda", 384, 512, 8192)
    assert rep_auto["cu_per_hour"] == pytest.approx(2.73)
    assert rep_auto["cu_per_hour_source"] == "auto"
    assert rep_auto["phase1a_total_estimated_cu"] == pytest.approx(
        rep_auto["phase1a_total_estimated_hours"] * 2.73
    )

    args_explicit = argparse.Namespace(
        arms=["D8", "D12"],
        phase1_tokens=500_000_000,
        cu_per_hour=9.5,
        cpu_smoke=False,
    )
    rep_explicit = loop_calibrate.build_report(dummy_records, args_explicit, "cuda", 384, 512, 8192)
    assert rep_explicit["cu_per_hour"] == pytest.approx(9.5)
    assert rep_explicit["cu_per_hour_source"] == "explicit"
    assert rep_explicit["phase1a_total_estimated_cu"] == pytest.approx(
        rep_explicit["phase1a_total_estimated_hours"] * 9.5
    )


# -----------------------------------------------------------------------------
# 2. GPU VRAM-Aware device_batch_tokens Selection
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("total_batch", "d_model", "max_seq", "vram_gib", "expected_dev_batch"),
    [
        # L4 (22.5 GiB): Phase 1A/2A keeps 32768; Phase 3 drops to 16384 (grad_accum=2)
        (32768, 384, 512, 22.5, 32768),
        (32768, 512, 2048, 22.5, 16384),
        # A100 40GB / 80GB & H100 80GB: keep 32768 across all phases
        (32768, 384, 512, 40.0, 32768),
        (32768, 512, 2048, 40.0, 32768),
        (32768, 512, 2048, 80.0, 32768),
        # T4 (15 GiB): conservative micro-batches
        (32768, 384, 512, 15.0, 16384),
        (32768, 512, 2048, 15.0, 8192),
        # 8 GiB consumer GPU
        (32768, 384, 512, 8.0, 8192),
        (32768, 512, 2048, 8.0, 4096),
    ],
)
def test_recommend_device_batch_tokens(total_batch, d_model, max_seq, vram_gib, expected_dev_batch):
    dev_batch = loop_colab.recommend_device_batch_tokens(
        total_batch_size=total_batch,
        d_model=d_model,
        max_seq_len=max_seq,
        vram_gib=vram_gib,
    )
    assert dev_batch == expected_dev_batch
    assert total_batch % dev_batch == 0
    assert dev_batch % max_seq == 0


def test_max_seq_len_from_schedule():
    assert loop_colab.max_seq_len_from_schedule(512, "") == 512
    assert loop_colab.max_seq_len_from_schedule(512, "512:0.3,1024:0.4,2048:0.3") == 2048


# -----------------------------------------------------------------------------
# 3. Atomic Checkpoint Sync, Pruning & Cache Skipping
# -----------------------------------------------------------------------------
def test_sync_checkpoint_dir_atomic_pruning_and_metrics_preserved(tmp_path):
    local_dir = tmp_path / "local"
    sync_dir = tmp_path / "drive"
    local_dir.mkdir()
    sync_dir.mkdir()

    # Seed older checkpoints + stale .tmp + metrics.json on sync_dir
    for step in (1, 2):
        (sync_dir / f"model_{step:06d}.pt").write_bytes(b"m")
        (sync_dir / f"meta_{step:06d}.json").write_text("{}", encoding="utf-8")
        (sync_dir / f"optim_{step:06d}_rank0.pt").write_bytes(b"o")
        (sync_dir / f"step_{step:04d}.pt").write_bytes(b"s")
    (sync_dir / "stale.tmp").write_bytes(b"partial")
    (sync_dir / "metrics.json").write_text('{"completed": false}', encoding="utf-8")

    # Local has steps 2, 3, 4 (plus an in-flight .tmp that must not be synced)
    for step in (2, 3, 4):
        (local_dir / f"model_{step:06d}.pt").write_bytes(f"model-{step}".encode())
        (local_dir / f"meta_{step:06d}.json").write_text(json.dumps({"step": step}), encoding="utf-8")
        (local_dir / f"optim_{step:06d}_rank0.pt").write_bytes(f"opt-{step}".encode())
    (local_dir / "model_000005.pt.tmp").write_bytes(b"inflight")

    cache: dict[str, tuple[int, int]] = {}
    stats1 = loop_colab.sync_checkpoint_dir(
        local_dir=local_dir,
        sync_dir=sync_dir,
        keep_checkpoints=2,
        synced_cache=cache,
        mirror_deletions=True,
    )
    assert "model_000005.pt.tmp" not in stats1["copied"]
    assert not any(p.name.endswith(".tmp") for p in sync_dir.iterdir())
    # Only steps 3 and 4 remain (step 1 & 2 pruned by keep_checkpoints=2; step_*.pt removed)
    assert not (sync_dir / "model_000001.pt").exists()
    assert not (sync_dir / "model_000002.pt").exists()
    assert not (sync_dir / "step_0001.pt").exists()
    assert (sync_dir / "model_000003.pt").is_file()
    assert (sync_dir / "model_000004.pt").is_file()
    assert (sync_dir / "metrics.json").is_file()

    # Second sync with unchanged local steps 3 & 4 should skip re-copying them
    for fname in ("model_000002.pt", "meta_000002.json", "optim_000002_rank0.pt"):
        (local_dir / fname).unlink()
    stats2 = loop_colab.sync_checkpoint_dir(
        local_dir=local_dir,
        sync_dir=sync_dir,
        keep_checkpoints=2,
        synced_cache=cache,
        mirror_deletions=True,
    )
    assert stats2["copied"] == []
    assert "model_000004.pt" in stats2["skipped"]


def test_empty_local_dir_never_wipes_existing_drive_checkpoints(tmp_path):
    """Regression test: empty local_dir must never prune/delete existing Drive checkpoints."""
    local_dir = tmp_path / "empty_local"
    sync_dir = tmp_path / "drive_with_ckpts"
    local_dir.mkdir()
    sync_dir.mkdir()

    (sync_dir / "model_000250.pt").write_bytes(b"weights")
    (sync_dir / "meta_000250.json").write_text('{"step": 250}', encoding="utf-8")
    (sync_dir / "optim_000250_rank0.pt").write_bytes(b"optim")
    (sync_dir / "metrics.json").write_text('{"completed": false}', encoding="utf-8")

    # Even if local_dir has only an in-flight .tmp file, Drive must stay intact
    (local_dir / "model_000500.pt.tmp").write_bytes(b"partial")

    stats = loop_colab.sync_checkpoint_dir(
        local_dir=local_dir,
        sync_dir=sync_dir,
        keep_checkpoints=2,
        mirror_deletions=True,
    )
    assert stats == {"copied": [], "skipped": [], "pruned": 0}
    assert (sync_dir / "model_000250.pt").is_file()
    assert (sync_dir / "meta_000250.json").is_file()
    assert (sync_dir / "optim_000250_rank0.pt").is_file()
    assert (sync_dir / "metrics.json").is_file()


# -----------------------------------------------------------------------------
# 4. End-to-End `--sync-dir` Mid-Arm Preemption Resume & Transient I/O Safety
# -----------------------------------------------------------------------------
def test_loop_train_sync_dir_preemption_resume_and_io_error(tmp_path, monkeypatch):
    prev_dynamo_disable = torch._dynamo.config.disable
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        _run_sync_dir_end_to_end(tmp_path, monkeypatch)
    finally:
        torch._dynamo.config.disable = prev_dynamo_disable
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def _run_sync_dir_end_to_end(tmp_path, monkeypatch):
    data_dir = loop_calibrate.create_cpu_smoke_dataset(
        str(tmp_path / "smoke_data"), vocab_size=512, seq_len=64
    )
    local_out_1 = tmp_path / "local_run_1"
    sync_root = tmp_path / "drive_sync"

    # Run 4 steps with --save-every 2 and --keep-checkpoints 2 (no delete-opt so step 2 & 4 persist)
    common_args = [
        "--arm", "D8",
        "--seed", "42",
        "--data-dir", data_dir,
        "--d-model", "128",
        "--seq-len", "64",
        "--vocab-size", "512",
        "--tokens", "3072",
        "--total-batch-size", "512",
        "--device-batch-tokens", "512",
        "--eval-every", "2",
        "--save-every", "2",
        "--keep-checkpoints", "2",
        "--eval-tokens", "512",
        "--no-compile",
        "--device-type", "cpu",
    ]
    m1 = loop_train.main(
        common_args + ["--out-dir", str(local_out_1), "--sync-dir", str(sync_root), "--max-steps", "4"]
    )
    assert m1["completed"] is True
    assert m1["completed_steps"] == 4

    sync_arm_dir = sync_root / "D8" / "seed_42"
    # Verify periodic step 2 and final step 4 checkpoints were synced cleanly
    assert (sync_arm_dir / "model_000002.pt").is_file()
    assert (sync_arm_dir / "optim_000002_rank0.pt").is_file()
    assert (sync_arm_dir / "model_000004.pt").is_file()
    assert (sync_arm_dir / "optim_000004_rank0.pt").is_file()
    assert (sync_arm_dir / "metrics.json").is_file()

    # Simulate VM wipe + resume to 6 steps on fresh local_out_2 restored ONLY from sync_arm_dir
    # Remove metrics.json in sync_arm_dir to emulate a hard disconnect right after step 4 save
    (sync_arm_dir / "metrics.json").unlink()
    local_out_2 = tmp_path / "local_run_2"
    local_arm_2 = local_out_2 / "D8" / "seed_42"
    restored = loop_colab.restore_dir_from_drive(sync_arm_dir, local_arm_2)
    assert "model_000004.pt" in restored
    assert "optim_000004_rank0.pt" in restored

    m2 = loop_train.main(
        common_args
        + [
            "--out-dir", str(local_out_2),
            "--sync-dir", str(sync_root),
            "--max-steps", "6",
            "--delete-opt-on-finish",
        ]
    )
    assert m2["completed"] is True
    assert m2["completed_steps"] == 6
    assert m2["sync_dir"] == str(sync_arm_dir)

    # Verify final sync pruned step 2 AND removed optim_*.pt on Drive while preserving metrics.json
    assert not (sync_arm_dir / "model_000002.pt").exists()
    assert not any(p.name.startswith("optim_") for p in sync_arm_dir.iterdir())
    assert (sync_arm_dir / "model_000004.pt").is_file()
    assert (sync_arm_dir / "model_000006.pt").is_file()
    assert json.loads((sync_arm_dir / "metrics.json").read_text(encoding="utf-8"))["completed"] is True

    # Part B: Transient Drive I/O error during --sync-dir must NOT crash training
    def flaky_sync(*args, **kwargs):
        raise OSError("Simulated Drive FUSE disconnect")

    monkeypatch.setattr(loop_train, "sync_checkpoint_dir", flaky_sync)
    local_out_3 = tmp_path / "local_run_3"
    m3 = loop_train.main(
        common_args
        + [
            "--out-dir", str(local_out_3),
            "--sync-dir", str(tmp_path / "broken_drive"),
            "--max-steps", "2",
            "--no-resume",
        ]
    )
    assert m3["completed"] is True
    assert (local_out_3 / "D8" / "seed_42" / "metrics.json").is_file()


# -----------------------------------------------------------------------------
# 5. Smart Cell 3 Calibration Reuse & GPU-Change Archival
# -----------------------------------------------------------------------------
def test_calibration_reuse_and_gpu_change_archival(tmp_path):
    drive_root = tmp_path / "drive_root"
    calib_dir = tmp_path / "calib_local"
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    calls: list[list[str]] = []

    def make_fake_runner(gpu_label: str, cu_rate: float):
        def _run(cmd: list[str]):
            calls.append(cmd)
            out_idx = cmd.index("--out-dir") + 1
            tok_idx = cmd.index("--phase1-tokens") + 1
            eff_cu = float(cmd[cmd.index("--cu-per-hour") + 1]) if "--cu-per-hour" in cmd else cu_rate
            out_path = Path(cmd[out_idx]) / "calibration_report.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "gpu_model": gpu_label,
                "d_model": 384,
                "seq_len": 512,
                "vocab_size": 8192,
                "phase1_tokens": int(cmd[tok_idx]),
                "cu_per_hour": eff_cu,
                "cu_per_hour_source": "explicit" if "--cu-per-hour" in cmd else "auto",
                "recommended_use_flex_doc_mask": True,
                "runs": [],
            }
            out_path.write_text(json.dumps(report), encoding="utf-8")
        return _run

    # 1. First run on L4 executes subprocess and writes Drive report
    rep1 = loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        current_gpu="NVIDIA L4",
        vram_gib=22.5,
        runner=make_fake_runner("NVIDIA L4", 2.73),
    )
    assert len(calls) == 1
    assert "--cu-per-hour" not in calls[0]
    assert rep1["gpu_model"] == "NVIDIA L4"
    assert (drive_root / "calibration_report.json").is_file()

    # 2. Second run on same L4 with same phase1_tokens reuses report (no subprocess)
    rep2 = loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        force_recalibrate=False,
        current_gpu="NVIDIA L4",
        vram_gib=22.5,
        runner=make_fake_runner("NVIDIA L4", 2.73),
    )
    assert len(calls) == 1
    assert rep2["gpu_model"] == "NVIDIA L4"

    # 2b. Changing phase1_tokens invalidates cache and re-calibrates
    rep2b = loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        phase1_tokens=250_000_000,
        force_recalibrate=False,
        current_gpu="NVIDIA L4",
        vram_gib=22.5,
        runner=make_fake_runner("NVIDIA L4", 2.73),
    )
    assert len(calls) == 2
    assert rep2b["phase1_tokens"] == 250_000_000

    # 2c. Explicit cu_per_hour mismatch invalidates cache and re-calibrates
    rep2c = loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        phase1_tokens=250_000_000,
        cu_per_hour=5.5,
        force_recalibrate=False,
        current_gpu="NVIDIA L4",
        vram_gib=22.5,
        runner=make_fake_runner("NVIDIA L4", 2.73),
    )
    assert len(calls) == 3
    assert rep2c["cu_per_hour"] == pytest.approx(5.5)

    # 3. GPU switch to A100 archives L4 report and runs new calibration
    rep3 = loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        force_recalibrate=False,
        current_gpu="NVIDIA A100-SXM4-40GB",
        vram_gib=40.0,
        runner=make_fake_runner("NVIDIA A100-SXM4-40GB", 13.0),
    )
    assert len(calls) == 4
    assert rep3["gpu_model"] == "NVIDIA A100-SXM4-40GB"
    archived = drive_root / "calibration_report_nvidia_l4.json"
    assert archived.is_file()
    assert json.loads(archived.read_text(encoding="utf-8"))["gpu_model"] == "NVIDIA L4"

    # 4. Explicit force_recalibrate=True re-runs on same GPU
    loop_colab.run_or_load_calibration(
        data_dir=data_dir,
        drive_root=drive_root,
        calib_dir=calib_dir,
        force_recalibrate=True,
        current_gpu="NVIDIA A100-SXM4-40GB",
        vram_gib=40.0,
        runner=make_fake_runner("NVIDIA A100-SXM4-40GB", 13.0),
    )
    assert len(calls) == 5


# -----------------------------------------------------------------------------
# 6. Notebook JSON Validity & Cell 5 Standalone Execution After Restart
# -----------------------------------------------------------------------------
def test_notebook_json_valid_and_cell5_standalone_imports(monkeypatch):
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) == 6

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        compile(src, f"{NOTEBOOK_PATH.name}#cell-{idx}", "exec")

    cell3_src = "".join(code_cells[2]["source"])
    cell4_src = "".join(code_cells[3]["source"])
    cell5_src = "".join(code_cells[4]["source"])

    assert "FORCE_RECALIBRATE = False" in cell3_src
    assert "run_or_load_calibration" in cell3_src
    assert "ensure_colab_env()" in cell3_src
    assert "cu_per_hour_source', 'legacy'" in cell3_src
    assert "from scripts.loop_colab import" in cell4_src
    assert "ensure_colab_env()" in cell4_src
    assert "from scripts.loop_colab import" in cell5_src
    assert "ensure_colab_env()" in cell5_src
    assert "RUN_PHASE2 = False" in cell5_src
    assert "RUN_PHASE2B = False" in cell5_src
    assert "RUN_PHASE3 = False" in cell5_src
    assert "PHASE3_WINNER_ARM" in cell5_src

    # Execute Cell 5 in a completely fresh namespace (simulating Colab kernel restart without Cells 1-4)
    monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    fresh_ns: dict = {}
    exec(compile(cell5_src, f"{NOTEBOOK_PATH.name}#cell-5", "exec"), fresh_ns)
    assert callable(fresh_ns["run_arm_suite"])
    assert callable(fresh_ns["summarize_diagnostics"])
    assert fresh_ns["RUN_PHASE2"] is False
    assert fresh_ns["RUN_PHASE2B"] is False
    assert fresh_ns["RUN_PHASE3"] is False
    assert fresh_ns["PHASE2B_ARMS"] == ["Read_XSA", "Read_XSA_LoRA_v2"]
    assert fresh_ns["PHASE3_WINNER_ARM"] == "Read_XSA"
    assert fresh_ns["DRIVE_ROOT"] == loop_colab.DEFAULT_DRIVE_ROOT
    assert isinstance(fresh_ns["USE_FLEX_DOC_MASK"], bool)
    assert os.environ.get("NANOCHAT_BASE_DIR") == "/content/nanochat_cache"
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"


def test_run_arm_suite_passes_sync_dir_vram_batch_and_skips_redundant_sync(tmp_path, monkeypatch):
    captured_cmds: list[list[str]] = []
    fallback_sync_calls = 0

    monkeypatch.setattr(loop_colab, "detect_gpu_info", lambda: ("NVIDIA L4", 22.5))
    orig_sync_dir_to_drive = loop_colab.sync_dir_to_drive

    def tracked_sync(*args, **kwargs):
        nonlocal fallback_sync_calls
        fallback_sync_calls += 1
        return orig_sync_dir_to_drive(*args, **kwargs)

    monkeypatch.setattr(loop_colab, "sync_dir_to_drive", tracked_sync)

    # Case 1: Subprocess already synced cleanly via --sync-dir -> finally skips redundant upload
    def fake_runner_already_synced(cmd: list[str]):
        captured_cmds.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        sync_dir = Path(cmd[cmd.index("--sync-dir") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        seed = cmd[cmd.index("--seed") + 1]
        arm_dir = out_dir / arm / f"seed_{seed}"
        drive_arm_dir = sync_dir / arm / f"seed_{seed}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "model_000001.pt").write_bytes(b"weights")
        (arm_dir / "metrics.json").write_text(
            json.dumps({"completed": True, "arm": arm, "seed": int(seed), "val_bpb": 1.23}),
            encoding="utf-8",
        )
        orig_sync_dir_to_drive(arm_dir, drive_arm_dir, keep_checkpoints=2)

    local_out = tmp_path / "local_p3"
    drive_out = tmp_path / "drive_p3"
    res = loop_colab.run_arm_suite(
        arms=["D8"],
        seeds=[42],
        local_out=local_out,
        drive_out=drive_out,
        d_model=512,
        seq_len=2048,
        tokens=1024,
        use_flex=True,
        seq_schedule="512:0.3,1024:0.4,2048:0.3",
        total_batch_size=32768,
        device_batch_tokens=None,
        data_dir=tmp_path / "data",
        runner=fake_runner_already_synced,
    )
    assert len(res) == 1
    cmd = captured_cmds[0]
    assert cmd[cmd.index("--sync-dir") + 1] == str(drive_out)
    assert cmd[cmd.index("--device-batch-tokens") + 1] == "16384"
    assert (drive_out / "D8" / "seed_42" / "metrics.json").is_file()
    assert fallback_sync_calls == 0

    # Case 2: Subprocess did NOT finish syncing to Drive -> finally runs fallback sync
    def fake_runner_unsynced(cmd: list[str]):
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        seed = cmd[cmd.index("--seed") + 1]
        arm_dir = out_dir / arm / f"seed_{seed}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "metrics.json").write_text(
            json.dumps({"completed": True, "arm": arm, "seed": int(seed), "val_bpb": 1.20}),
            encoding="utf-8",
        )

    res2 = loop_colab.run_arm_suite(
        arms=["D12"],
        seeds=[42],
        local_out=local_out,
        drive_out=drive_out,
        d_model=512,
        seq_len=2048,
        tokens=1024,
        use_flex=True,
        total_batch_size=32768,
        device_batch_tokens=None,
        data_dir=tmp_path / "data",
        runner=fake_runner_unsynced,
    )
    assert len(res2) == 1
    assert fallback_sync_calls == 1
    assert (drive_out / "D12" / "seed_42" / "metrics.json").is_file()
