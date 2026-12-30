"""
Fast CPU unit tests for Scheme 2 (GPT-2-loop Read_XSA: 12->20L, d=1024, 12B tokens)
production preset, weight-decay scaling fix, SFT checkpoint round-trip, resumable
sync/history helpers in `scripts/base_train.py`, and `notebooks/gpt2_loop_prod.ipynb`.

Run:
    CUDA_VISIBLE_DEVICES="" pytest -v tests/test_gpt2_loop_prod.py
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from nanochat.checkpoint_manager import prune_checkpoints, save_checkpoint
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.loop_configs import LOOP_PRESETS, build_loop_preset_config
from scripts import base_train
from scripts.loop_colab import sync_checkpoint_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
PROD_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "gpt2_loop_prod.ipynb"


@contextmanager
def _cpu_safe_optimizer_env():
    need_disable = not torch.cuda.is_available() and importlib.util.find_spec("setuptools") is None
    prev = torch._dynamo.config.disable
    if need_disable:
        torch._dynamo.config.disable = True
    try:
        yield
    finally:
        torch._dynamo.config.disable = prev


# -----------------------------------------------------------------------------
# 1. Exact gpt2_loop_d1024 Param Counts & FLOPs/tok (meta device)
# -----------------------------------------------------------------------------
def test_gpt2_loop_d1024_exact_params_and_flops():
    assert "gpt2_loop_d1024" in LOOP_PRESETS
    cfg = build_loop_preset_config(
        "gpt2_loop_d1024",
        vocab_size=32768,
        sequence_len=2048,
        window_pattern="L",
        bos_token_id=32759,
        use_flex_doc_mask=False,
    )
    assert cfg.n_layer == 20
    assert cfg.n_embd == 1024
    assert cfg.n_head == 8 and cfg.n_kv_head == 8
    assert cfg.loop_start == 2 and cfg.loop_len == 8 and cfg.loop_reps == 2
    assert cfg.read_mode == "convex"
    assert cfg.xsa_layers == "16,17,18,19"
    assert cfg.ve_mode == "shared"
    assert cfg.backout_mode == "off"
    assert cfg.bos_smear_fix is True

    with torch.device("meta"):
        model = GPT(cfg)

    assert model.n_phys == 12
    assert len(model.schedule) == 20
    assert model.read_tap_layers == (1, 5, 9)
    assert model.read_entry_layer == 10

    counts = model.num_scaling_params()
    assert counts["wte"] == 33_554_432
    assert counts["lm_head"] == 33_554_432
    assert counts["value_embeds"] == 201_326_592
    assert counts["transformer_matrices"] == 150_995_520
    assert counts["scalars"] == 66
    assert counts["loop_params"] == 1_027
    assert counts["total"] == 419_432_069

    flops = model.estimate_flops()
    assert flops == pytest.approx(2.2146e9, rel=1e-3)


# -----------------------------------------------------------------------------
# 2. Scaled-Down 12->20L Forward/Backward & KVCache T=1 Decode Equivalence
# -----------------------------------------------------------------------------
def test_scaled_12_to_20_read_xsa_train_and_kvcache_decode():
    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=128,
        n_layer=20,
        n_head=1,
        n_kv_head=1,
        n_embd=128,
        window_pattern="L",
        loop_start=2,
        loop_len=8,
        loop_reps=2,
        read_mode="convex",
        xsa_layers="16,17,18,19",
        ve_mode="shared",
        backout_mode="off",
        bos_smear_fix=True,
        bos_token_id=0,
    )
    torch.manual_seed(42)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    model.init_weights()
    assert model.n_phys == 12
    assert model.read_tap_layers == (1, 5, 9)

    opt = model.setup_optimizer()
    idx = torch.randint(1, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model(idx, targets)
        loss.backward()
        with _cpu_safe_optimizer_env():
            opt.step()

    model.eval()
    prompt = torch.tensor([[0, 7, 13, 29, 41, 5, 0, 19, 63, 11]])
    with torch.no_grad():
        full_logits = model(prompt)
        kv = KVCache(
            batch_size=1,
            num_heads=cfg.n_kv_head,
            seq_len=32,
            head_dim=cfg.n_embd // cfg.n_head,
            num_layers=cfg.n_layer,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        prefill = model(prompt[:, :6], kv_cache=kv)
        torch.testing.assert_close(prefill, full_logits[:, :6], atol=1e-4, rtol=1e-4)
        dec = [model(prompt[:, t : t + 1], kv_cache=kv) for t in range(6, prompt.size(1))]
        torch.testing.assert_close(torch.cat(dec, dim=1), full_logits[:, 6:], atol=1e-4, rtol=1e-4)
        assert kv.get_pos() == prompt.size(1)


# -----------------------------------------------------------------------------
# 3. Exact weight_decay_scaled Fix at target_tokens=12B
# -----------------------------------------------------------------------------
def test_weight_decay_scaled_at_12b_tokens():
    # Dense d12 (d=768, V=32768) reference D_REF
    d12_cfg = GPTConfig(
        sequence_len=2048, vocab_size=32768, n_layer=12, n_head=6, n_kv_head=6, n_embd=768, window_pattern="L"
    )
    with torch.device("meta"):
        d12_ref = GPT(d12_cfg)
        prod_model = GPT(build_loop_preset_config("gpt2_loop_d1024", vocab_size=32768, sequence_len=2048))

    d12_counts = d12_ref.num_scaling_params()
    d_ref = 12.0 * (d12_counts["transformer_matrices"] + d12_counts["lm_head"])
    assert d_ref == 1_321_210_944

    prod_counts = prod_model.num_scaling_params()
    prod_scaling_params = prod_counts["transformer_matrices"] + prod_counts["lm_head"]
    assert prod_scaling_params == 184_549_952

    num_iters, total_tokens, source = base_train.compute_training_horizon(
        num_iterations_arg=-1,
        target_tokens_arg=12_000_000_000,
        target_flops_arg=-1.0,
        target_param_data_ratio_arg=12.0,
        total_batch_size=524_288,
        num_flops_per_token=prod_model.estimate_flops(),
        num_scaling_params=prod_scaling_params,
    )
    assert source == "target_tokens"
    assert num_iters == 22_888
    assert total_tokens == 11_999_903_744

    wd = base_train.compute_scaled_weight_decay(
        base_weight_decay=0.28,
        total_batch_size=524_288,
        total_tokens=total_tokens,
        d_ref=d_ref,
        b_ref=2**19,
    )
    assert wd == pytest.approx(0.0308285, rel=1e-4)

    # Verify --num-iterations takes strict priority over --target-tokens
    n2, t2, s2 = base_train.compute_training_horizon(
        num_iterations_arg=100,
        target_tokens_arg=12_000_000_000,
        target_flops_arg=1e18,
        target_param_data_ratio_arg=12.0,
        total_batch_size=524_288,
        num_flops_per_token=prod_model.estimate_flops(),
        num_scaling_params=prod_scaling_params,
    )
    assert (n2, t2, s2) == (100, 52_428_800, "num_iterations")


# -----------------------------------------------------------------------------
# 4. chat_sft model_config Round-Trip (strict=True)
# -----------------------------------------------------------------------------
def test_chat_sft_model_config_preserves_loop_fields_and_roundtrips():
    sft_src = (REPO_ROOT / "scripts" / "chat_sft.py").read_text(encoding="utf-8")
    assert "**asdict(orig_model.config)" in sft_src

    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=128,
        n_layer=20,
        n_head=1,
        n_kv_head=1,
        n_embd=128,
        window_pattern="L",
        loop_start=2,
        loop_len=8,
        loop_reps=2,
        read_mode="convex",
        xsa_layers="16,17,18,19",
        ve_mode="shared",
        backout_mode="off",
        bos_smear_fix=True,
        bos_token_id=0,
    )
    torch.manual_seed(99)
    with torch.device("meta"):
        orig_model = GPT(cfg)
    orig_model.to_empty(device="cpu")
    orig_model.init_weights()
    orig_model.eval()

    # Exact dict saved by patched scripts/chat_sft.py
    saved_model_config = {**asdict(orig_model.config), "sequence_len": 32}
    reloaded_cfg = GPTConfig(**saved_model_config)
    with torch.device("meta"):
        reloaded = GPT(reloaded_cfg)
    reloaded.to_empty(device="cpu")
    reloaded.init_weights()
    reloaded.load_state_dict(copy.deepcopy(orig_model.state_dict()), strict=True, assign=True)
    reloaded.eval()

    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(orig_model(x), reloaded(x))


# -----------------------------------------------------------------------------
# 5. base_train Resumable Sync, Pruning, Auto-Resume & metrics_history.jsonl
# -----------------------------------------------------------------------------
def test_base_train_sync_auto_resume_prune_and_metrics_history(tmp_path):
    local_dir = tmp_path / "local_ckpt"
    sync_dir = tmp_path / "drive_ckpt"
    local_dir.mkdir()
    sync_dir.mkdir()

    # Write 3 complete checkpoints locally, prune to 2, sync to Drive
    for step in (500, 1000, 1500):
        save_checkpoint(
            str(local_dir),
            step,
            {"w": torch.tensor([float(step)])},
            {"opt": step},
            {"step": step, "val_bpb": 1.0 - step * 1e-5},
            rank=0,
        )
        base_train.append_metrics_history(
            str(local_dir / "metrics_history.jsonl"),
            {
                "step": step,
                "tokens": step * 524_288,
                "val_bpb": 1.0 - step * 1e-5,
                "core_metric": 0.26 if step == 1500 else None,
                "centered_results": {"arc_easy": 0.5} if step == 1500 else None,
                "mfu": 45.0,
                "wall_s": float(step),
                "train_s": float(step) * 0.9,
            },
        )
        prune_checkpoints(str(local_dir), keep_last=2, rank=0)
        sync_checkpoint_dir(local_dir, sync_dir, keep_checkpoints=2, mirror_deletions=True)

    # Step 500 pruned on both local and Drive; 1000 & 1500 + metrics_history.jsonl intact
    assert not (sync_dir / "model_000500.pt").exists()
    assert (sync_dir / "model_001000.pt").is_file()
    assert (sync_dir / "model_001500.pt").is_file()
    assert (sync_dir / "metrics_history.jsonl").is_file()

    # Add an incomplete partial checkpoint at step 2000 (missing optim) -> must be ignored!
    (sync_dir / "model_002000.pt").write_bytes(b"partial")
    (sync_dir / "meta_002000.json").write_text('{"step": 2000}', encoding="utf-8")

    # Simulate fresh VM auto-resume from Drive
    fresh_local = tmp_path / "fresh_vm_ckpt"
    resumed_step = base_train.resolve_auto_resume_step(str(fresh_local), sync_dir=str(sync_dir), rank=0)
    assert resumed_step == 1500
    assert (fresh_local / "model_001500.pt").is_file()
    assert (fresh_local / "optim_001500_rank0.pt").is_file()
    hist_lines = [
        json.loads(ln)
        for ln in (fresh_local / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(hist_lines) == 3
    assert hist_lines[-1]["core_metric"] == pytest.approx(0.26)

    # CLI parser smoke check for new production flags
    args = base_train.build_parser().parse_args([
        "--loop-preset", "gpt2_loop_d1024",
        "--window-pattern", "L",
        "--target-tokens", "12000000000",
        "--keep-checkpoints", "2",
        "--auto-resume",
        "--sync-dir", str(sync_dir),
    ])
    assert args.loop_preset == "gpt2_loop_d1024"
    assert args.use_flex_doc_mask is False
    assert args.target_tokens == 12_000_000_000
    assert args.keep_checkpoints == 2
    assert args.auto_resume is True


# -----------------------------------------------------------------------------
# 6. Production Notebook JSON Validity & Standalone Cell 4 Guard
# -----------------------------------------------------------------------------
def test_gpt2_loop_prod_notebook_valid_and_cell4_safe(monkeypatch):
    nb = json.loads(PROD_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for idx, cell in enumerate(code_cells, start=1):
        assert cell.get("outputs", []) == []
        src = "".join(cell["source"])
        compile(src, f"{PROD_NOTEBOOK_PATH.name}#cell-{idx}", "exec")

    c1 = "".join(code_cells[0]["source"])
    c2 = "".join(code_cells[1]["source"])
    c3 = "".join(code_cells[2]["source"])
    c4 = "".join(code_cells[3]["source"])
    assert "gpt2_loop_d1024" in c1 and "kernels" in c1
    assert "nanochat.dataset" in c2 and "200" in c2 and "tokenizer_v32k" in c2
    assert "--loop-preset" in c3 and "--auto-resume" in c3 and "--sync-dir" in c3 and "0.2565" in c3
    assert "RUN_SFT = False" in c4 and "scripts.chat_sft" in c4

    # Cell 4 must execute cleanly standalone right after a kernel restart
    monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    ns: dict = {}
    exec(compile(c4, f"{PROD_NOTEBOOK_PATH.name}#cell-4", "exec"), ns)
    assert ns["RUN_SFT"] is False
    assert os.environ.get("NANOCHAT_BASE_DIR") == "/content/nanochat_cache"
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
