"""
Comprehensive CPU unit tests for nanochat-loop v2 architecture, configs,
KV-cache routing, interventions, diagnostics, and checkpoint compatibility.

Run:
    CUDA_VISIBLE_DEVICES="" pytest -v tests/test_loop_gpt.py
"""

import copy
import importlib.util
import math
from contextlib import contextmanager
import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig, CausalSelfAttention, HAS_FLEX_ATTENTION, has_ve
from nanochat.engine import KVCache
from nanochat.loop_configs import SUPPORTED_ARMS, build_arm_config

# Raise Dynamo cache limit for multi-shape test suite in a single pytest process
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 512
    )


@contextmanager
def _cpu_safe_optimizer_env():
    """
    On CPU without setuptools, MuonAdamW's @torch.compile kernels cannot invoke Inductor.
    Temporarily disable Dynamo for optimizer.step() and restore immediately afterward.
    """
    need_disable = not torch.cuda.is_available() and importlib.util.find_spec("setuptools") is None
    prev = torch._dynamo.config.disable
    if need_disable:
        torch._dynamo.config.disable = True
    try:
        yield
    finally:
        torch._dynamo.config.disable = prev


def _step_optimizer(opt):
    with _cpu_safe_optimizer_env():
        opt.step()


def _make_model(cfg: GPTConfig, seed: int = 42) -> GPT:
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    model.init_weights()
    return model


def _train_steps(model: GPT, idx: torch.Tensor, targets: torch.Tensor, steps: int = 2):
    opt = model.setup_optimizer()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model(idx, targets)
        loss.backward()
        _step_optimizer(opt)
    return opt


# -----------------------------------------------------------------------------
# 1. Upstream / d24 Backward Compatibility
# -----------------------------------------------------------------------------
def test_upstream_default_config_and_legacy_checkpoint_compat():
    legacy_meta_cfg = {
        "sequence_len": 64,
        "vocab_size": 128,
        "n_layer": 4,
        "n_head": 2,
        "n_kv_head": 2,
        "n_embd": 64,
        "window_pattern": "SSSL",
    }
    cfg = GPTConfig(**legacy_meta_cfg)
    assert cfg.loop_start == -1
    assert cfg.loop_len == 0
    assert cfg.loop_reps == 1
    assert cfg.ve_mode == "shared"
    assert cfg.backout_mode == "default"
    assert cfg.bos_smear_fix is False
    assert cfg.read_mode == "none"
    assert cfg.loop_norm_gains is False
    assert cfg.loop_lora_rank == 0
    assert cfg.use_flex_doc_mask is False
    assert cfg.delayed_loop is False

    m1 = _make_model(cfg, seed=7)
    sd = m1.state_dict()
    expected_extra_prefixes = ("read_", "loop_ve_gates", "loop_norm_", "loop_lora_", "pass2_alpha")
    for k in sd.keys():
        assert not any(p in k for p in expected_extra_prefixes), f"Unexpected key in default model: {k}"

    # Verify strict load_state_dict via meta-init path matching checkpoint_manager.py
    with torch.device("meta"):
        m2 = GPT(GPTConfig(**legacy_meta_cfg))
    m2.to_empty(device="cpu")
    m2.init_weights()
    m2.load_state_dict(copy.deepcopy(sd), strict=True, assign=True)

    idx = torch.randint(0, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))
    m1.eval()
    m2.eval()
    with torch.no_grad():
        torch.testing.assert_close(m1(idx), m2(idx))
    loss = m2(idx, targets)
    loss.backward()
    opt = m2.setup_optimizer()
    _step_optimizer(opt)


# -----------------------------------------------------------------------------
# 2. All 11 Arms, Parameter Counts, VE Parity & Backout Modes
# -----------------------------------------------------------------------------
def test_all_arms_param_counts_flops_and_ve_modes():
    models = {
        arm: _make_model(build_arm_config(arm, d_model=128, seq_len=32, vocab_size=256))
        for arm in SUPPORTED_ARMS
    }

    p_d8 = models["D8"].num_scaling_params()
    p_d12 = models["D12"].num_scaling_params()
    p_l2 = models["L2"].num_scaling_params()
    p_ve_ctrl = models["VE_ctrl"].num_scaling_params()
    p_static = models["Static"].num_scaling_params()
    p_read = models["Read_v1"].num_scaling_params()
    p_norm_lora = models["L2_NormLoRA"].num_scaling_params()

    # L2 shares 8 physical blocks with D8 while running 12 logical layers (same FLOPs as D12)
    assert p_l2["transformer_matrices"] == p_d8["transformer_matrices"]
    assert p_d12["transformer_matrices"] == (p_d8["transformer_matrices"] * 12) // 8
    assert models["L2"].estimate_flops() == models["D12"].estimate_flops()
    assert models["D12"].estimate_flops() > models["D8"].estimate_flops()

    # VE_ctrl drops Pass 2 VE with zero extra parameters over L2 / D8
    assert p_ve_ctrl["total"] == p_l2["total"]
    assert p_ve_ctrl["value_embeds"] == p_d8["value_embeds"]
    assert p_static["loop_params"] == 3
    assert p_read["loop_params"] == 3 + 128
    assert p_norm_lora["loop_params"] > 0

    # Phase 2B arms: Read_XSA (+0 over Read_v1), Read_XSA_LoRA_v2 (+4*2*128*16), Read_XSA_Delay (+1)
    assert models["Read_XSA"].num_scaling_params()["total"] == p_read["total"]
    assert models["Read_XSA"].config.loop_norm_gains is False
    assert models["Read_XSA"].config.loop_lora_rank == 0
    assert models["Read_XSA"].config.xsa_layers == "8,9,10,11"
    assert models["Read_XSA_LoRA_v2"].num_scaling_params()["total"] == p_read["total"] + 4 * 2 * 128 * 16
    assert models["Read_XSA_LoRA_v2"].config.loop_norm_gains is False
    assert models["Read_XSA_LoRA_v2"].config.delayed_loop is False
    assert models["Read_XSA_Delay"].num_scaling_params()["total"] == p_read["total"] + 1
    assert models["Read_XSA_Delay"].config.delayed_loop is True
    assert models["Read_XSA_Delay"].config.loop_norm_gains is False

    # Forward/backward smoke on every arm
    idx = torch.randint(1, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    for arm, m in models.items():
        if m.config.delayed_loop:
            assert not m.loop_active
            assert m.estimate_flops() == models["D8"].estimate_flops()
        _train_steps(m, idx, targets, steps=1)

    # Check untied_gate and untied_all VE modes
    cfg_ug = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg_ug.ve_mode = "untied_gate"
    m_ug = _make_model(cfg_ug)
    assert m_ug.num_scaling_params()["value_embeds"] == p_d8["value_embeds"]
    assert set(m_ug.loop_ve_gates.keys()) == {"7", "9"}
    _train_steps(m_ug, idx, targets, steps=1)

    cfg_ua = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg_ua.ve_mode = "untied_all"
    m_ua = _make_model(cfg_ua)
    assert set(m_ua.value_embeds.keys()) == {"1", "3", "5", "7", "9", "11"}
    assert set(m_ua.loop_ve_gates.keys()) == {"7", "9"}
    _train_steps(m_ua, idx, targets, steps=1)

    # Odd loop_len breaks VE parity unless ve_mode == "none_pass2"
    bad_cfg = GPTConfig(
        sequence_len=32, vocab_size=256, n_layer=10, n_head=1, n_kv_head=1, n_embd=128,
        loop_start=1, loop_len=3, loop_reps=2, ve_mode="shared",
    )
    with pytest.raises(AssertionError, match="VE parity"):
        GPT(bad_cfg)


def test_backout_modes():
    idx = torch.randint(1, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    cfg_off = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg_off.backout_mode = "off"
    m_off = _make_model(cfg_off)
    assert not m_off.backout_lambda.requires_grad
    assert m_off.backout_lambda.item() == 0.0
    _train_steps(m_off, idx, targets, steps=1)

    cfg_p1 = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg_p1.backout_mode = "pass1_end"
    m_p1 = _make_model(cfg_p1)
    assert m_p1._get_backout_layer() == 5
    _train_steps(m_p1, idx, targets, steps=1)

    cfg_def = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg_def.backout_mode = "default"
    m_def = _make_model(cfg_def)
    assert m_def._get_backout_layer() == 6
    _train_steps(m_def, idx, targets, steps=1)


# -----------------------------------------------------------------------------
# 3. Read Gate: Strictly Convex Identity & Non-Zero Step-0 Gradients
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("read_mode", ["static", "convex", "conditioned"])
def test_read_gate_convex_identity_and_step0_grads(read_mode):
    cfg = build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256)
    cfg.read_mode = read_mode
    model = _make_model(cfg)
    assert model.read_tap_layers == (1, 3, 5)
    assert model.read_entry_layer == 6

    B, T, D = 2, 12, 128
    h_a = torch.randn(B, T, D)
    h_b = torch.randn(B, T, D)
    h_last = torch.randn(B, T, D)

    out, w = model._compute_read(h_a, h_b, h_last)
    assert w.shape[-1] == 3
    assert (w >= 0).all()
    torch.testing.assert_close(w.sum(dim=-1), torch.ones_like(w.sum(dim=-1)), atol=1e-6, rtol=1e-6)
    assert (w[..., 2] > 0.99).all()

    # Exact identity when w == [0, 0, 1]
    with torch.no_grad():
        saved_bias = model.read_bias.clone()
        model.read_bias.copy_(torch.tensor([-100.0, -100.0, 0.0]))
        out_id, w_id = model._compute_read(h_a, h_b, h_last)
        torch.testing.assert_close(out_id, h_last, atol=1e-5, rtol=1e-5)
        assert w_id[..., 2].min().item() > 0.9999
        model.read_bias.copy_(saved_bias)

    # Non-zero step-0 gradients even on an initialized model
    # First run 1 step on trunk so c_proj isn't identically zero, OR test directly on _compute_read + full forward
    idx = torch.randint(1, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    # Give c_proj small non-zero weights so residual changes across layers at step 0
    with torch.no_grad():
        for b in model.transformer.h:
            b.attn.c_proj.weight.normal_(std=0.02)
            b.mlp.c_proj.weight.normal_(std=0.02)
    loss = model(idx, targets)
    loss.backward()

    assert model.read_bias.grad is not None and model.read_bias.grad.abs().max().item() > 0
    if read_mode == "convex":
        assert model.read_q.grad is not None and model.read_q.grad.abs().max().item() > 0
    elif read_mode == "conditioned":
        assert model.read_w_b.grad is not None and model.read_w_b.grad.abs().max().item() > 0

    # General tap layer check for loop_start=1, loop_len=2
    cfg_small = GPTConfig(
        sequence_len=32, vocab_size=256, n_layer=6, n_head=1, n_kv_head=1, n_embd=128,
        loop_start=1, loop_len=2, loop_reps=2, read_mode=read_mode, backout_mode="off",
    )
    m_small = _make_model(cfg_small)
    assert m_small.read_tap_layers == (0, 1, 2)
    assert m_small.read_entry_layer == 3
    _train_steps(m_small, idx, targets, steps=1)


# -----------------------------------------------------------------------------
# 4. DelayedRec: Zero-Shock Transition & pass2_alpha Gradient
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["DelayedRec", "Best_Combo", "Read_XSA_Delay"])
def test_delayed_loop_zero_shock_and_pass2_alpha_grad(arm):
    cfg = build_arm_config(arm, d_model=128, seq_len=32, vocab_size=256)
    model = _make_model(cfg)
    d8_ref = _make_model(build_arm_config("D8", d_model=128, seq_len=32, vocab_size=256))
    l2_ref = _make_model(build_arm_config("L2", d_model=128, seq_len=32, vocab_size=256))

    assert model.loop_active is False
    assert model.pass2_alpha.item() == 0.0
    assert model.estimate_flops() == d8_ref.estimate_flops()

    idx = torch.randint(1, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    # Train 3 steps in Phase 1 (loop_active=False) so trunk projections become non-zero
    opt = _train_steps(model, idx, targets, steps=3)
    assert model.pass2_alpha.item() == 0.0

    model.eval()
    with torch.no_grad():
        logits_phase1 = model(idx)

    # Flip loop_active False -> True at pass2_alpha == 0.0
    model.set_loop_active(True)
    assert model.loop_active is True
    assert model.estimate_flops() >= l2_ref.estimate_flops()

    with torch.no_grad():
        logits_phase2_init = model(idx)

    torch.testing.assert_close(logits_phase2_init, logits_phase1, atol=1e-5, rtol=1e-5)

    # Phase 2 step 0 must immediately produce non-zero gradient on pass2_alpha
    model.train()
    opt.zero_grad(set_to_none=True)
    loss2 = model(idx, targets)
    loss2.backward()
    assert model.pass2_alpha.grad is not None
    assert model.pass2_alpha.grad.abs().item() > 1e-7
    _step_optimizer(opt)
    assert model.pass2_alpha.item() != 0.0


# -----------------------------------------------------------------------------
# 5. BOSSmearFix & FlexAttention Doc Isolation
# -----------------------------------------------------------------------------
def test_bos_smear_fix_and_doc_isolation():
    bos_id = 0
    # Two documents packed into one sequence; doc2 starts at index 8 with BOS=0
    seq_a = torch.tensor([[0, 11, 12, 13, 14, 15, 16, 17, 0, 21, 22, 23, 24, 25, 26, 27]])
    seq_b = torch.tensor([[0, 91, 92, 93, 94, 95, 96, 97, 0, 21, 22, 23, 24, 25, 26, 27]])

    # Part A: BOSSmearFix alone (check embedding output directly with non-zero smear_lambda)
    cfg_nofix = GPTConfig(
        sequence_len=32, vocab_size=128, n_layer=2, n_head=1, n_kv_head=1, n_embd=128,
        bos_smear_fix=False, bos_token_id=bos_id, window_pattern="L",
    )
    cfg_fix = GPTConfig(
        sequence_len=32, vocab_size=128, n_layer=2, n_head=1, n_kv_head=1, n_embd=128,
        bos_smear_fix=True, bos_token_id=bos_id, window_pattern="L",
    )
    m_nofix = _make_model(cfg_nofix)
    m_fix = _make_model(cfg_fix)
    with torch.no_grad():
        m_nofix.smear_lambda.fill_(1.5)
        m_fix.smear_lambda.fill_(1.5)
        m_fix.load_state_dict(m_nofix.state_dict(), strict=True)

        emb_nofix_a = m_nofix._embed_and_smear(seq_a)
        emb_nofix_b = m_nofix._embed_and_smear(seq_b)
        assert (emb_nofix_a[:, 8] - emb_nofix_b[:, 8]).abs().max().item() > 1e-3

        emb_fix_a = m_fix._embed_and_smear(seq_a)
        emb_fix_b = m_fix._embed_and_smear(seq_b)
        torch.testing.assert_close(emb_fix_a[:, 8:], emb_fix_b[:, 8:], atol=1e-6, rtol=1e-6)

    # Part B: Full end-to-end doc isolation with BOSSmearFix + use_flex_doc_mask
    for win_pat in ("L", "SL"):
        cfg_doc = build_arm_config(
            "Read_v1", d_model=128, seq_len=32, vocab_size=128,
            bos_token_id=bos_id, use_flex_doc_mask=True, window_pattern=win_pat,
        )
        m_doc = _make_model(cfg_doc)
        with torch.no_grad():
            m_doc.smear_lambda.fill_(1.5)
            for b in m_doc.transformer.h:
                b.attn.c_proj.weight.normal_(std=0.02)
                b.mlp.c_proj.weight.normal_(std=0.02)
            m_doc.eval()
            logits_a = m_doc(seq_a)
            logits_b = m_doc(seq_b)
            # Doc 1 differs, so doc 1 logits differ; doc 2 logits must be identical!
            assert (logits_a[:, :8] - logits_b[:, :8]).abs().max().item() > 1e-4
            torch.testing.assert_close(logits_a[:, 8:], logits_b[:, 8:], atol=1e-5, rtol=1e-5)

    # Non-multiple-of-128 sequence length (T=33) with flex doc mask
    seq_33 = torch.randint(1, 128, (2, 33))
    seq_33[:, 0] = bos_id
    seq_33[:, 17] = bos_id
    t_33 = torch.randint(0, 128, (2, 33))
    cfg_33 = build_arm_config(
        "L2_XSA", d_model=128, seq_len=64, vocab_size=128,
        bos_token_id=bos_id, use_flex_doc_mask=True, window_pattern="SL",
    )
    m_33 = _make_model(cfg_33)
    _train_steps(m_33, seq_33, t_33, steps=1)


# -----------------------------------------------------------------------------
# 6. Zero-Copy GQA XSA Equivalence & Orthogonality
# -----------------------------------------------------------------------------
def test_zero_copy_gqa_xsa_equivalence_and_orthogonality():
    torch.manual_seed(0)
    cfg = GPTConfig(
        sequence_len=32, vocab_size=128, n_layer=2, n_head=8, n_kv_head=2, n_embd=128,
        window_pattern="L", xsa_layers="1",
    )
    attn = CausalSelfAttention(cfg, layer_idx=1, n_layers=2)
    with torch.no_grad():
        attn.c_proj.weight.normal_(std=0.05)

    B, T, C = 2, 12, 128
    x = torch.randn(B, T, C)
    ve = torch.randn(B, T, cfg.n_kv_head * (C // cfg.n_head))
    head_dim = C // cfg.n_head
    cos = torch.ones(1, T, 1, head_dim // 2)
    sin = torch.zeros(1, T, 1, head_dim // 2)

    # Capture pre-c_proj output via hook on c_proj
    captured = {}
    def hook(_mod, inputs, _out):
        captured["y_flat"] = inputs[0].detach()

    handle = attn.c_proj.register_forward_hook(hook)
    out_zero_copy = attn(x, ve, (cos, sin), window_size=(-1, 0), kv_cache=None, apply_xsa=True)
    handle.remove()

    # Check orthogonality against actual attention value vector v = c_v(x) + gate * ve
    with torch.no_grad():
        v = attn.c_v(x).view(B, T, cfg.n_kv_head, head_dim)
        gate = 3 * torch.sigmoid(attn.ve_gate(x[..., :attn.ve_gate_channels]))
        v = v + gate.unsqueeze(-1) * ve.view(B, T, cfg.n_kv_head, head_dim)

        y_heads = captured["y_flat"].view(B, T, cfg.n_head, head_dim)
        v_rep = torch.repeat_interleave(F.normalize(v, dim=-1, eps=1e-6), cfg.n_head // cfg.n_kv_head, dim=2)
        dot = (y_heads * v_rep).sum(dim=-1)
        assert dot.abs().max().item() < 1e-5, f"XSA output not orthogonal to v: max dot={dot.abs().max().item()}"

        # Also compare against explicit repeat_interleave projection on non-XSA attention output
        handle_no = attn.c_proj.register_forward_hook(hook)
        _ = attn(x, ve, (cos, sin), window_size=(-1, 0), kv_cache=None, apply_xsa=False)
        handle_no.remove()
        y_raw = captured["y_flat"].view(B, T, cfg.n_head, head_dim)
        y_ref = y_raw - (y_raw * v_rep).sum(dim=-1, keepdim=True) * v_rep
        out_ref = attn.c_proj(y_ref.view(B, T, C))
        torch.testing.assert_close(out_zero_copy, out_ref, atol=1e-5, rtol=1e-5)


# -----------------------------------------------------------------------------
# 7. Logical KV-Cache Prefill & Decode Equivalence
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arm",
    [
        "L2", "Read_v1", "VE_ctrl", "L2_NormLoRA", "L2_XSA", "DelayedRec", "Best_Combo",
        "Read_XSA", "Read_XSA_LoRA_v2", "Read_XSA_Delay",
    ],
)
def test_logical_kv_cache_prefill_decode_equivalence(arm):
    cfg = build_arm_config(arm, d_model=128, seq_len=32, vocab_size=128, bos_token_id=0)
    model = _make_model(cfg)
    idx = torch.randint(1, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))

    if cfg.delayed_loop:
        _train_steps(model, idx, targets, steps=1)
        model.set_loop_active(True)
    _train_steps(model, idx, targets, steps=2)
    model.eval()

    prompt = torch.tensor([[0, 5, 19, 42, 7, 88, 12, 0, 31, 64]])  # B=1, T=10 (with mid BOS)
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
        prefill_logits = model(prompt[:, :6], kv_cache=kv)
        assert kv.get_pos() == 6
        torch.testing.assert_close(prefill_logits, full_logits[:, :6], atol=1e-4, rtol=1e-4)

        decode_steps = []
        for t in range(6, prompt.size(1)):
            step_logits = model(prompt[:, t:t+1], kv_cache=kv)
            decode_steps.append(step_logits)
        decode_logits = torch.cat(decode_steps, dim=1)
        assert kv.get_pos() == prompt.size(1)
        torch.testing.assert_close(decode_logits, full_logits[:, 6:], atol=1e-4, rtol=1e-4)


# -----------------------------------------------------------------------------
# 8. Diagnostics, Interventions, Variable R, and Checkpoint Round-Trip
# -----------------------------------------------------------------------------
def test_diagnostics_interventions_variable_r_and_checkpoint_roundtrip():
    idx = torch.randint(1, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))
    token_bytes = torch.ones(128, dtype=torch.int32)
    token_bytes[0] = 0  # BOS contributes 0 bytes

    expected_keys = {
        "bpb_pass1", "bpb_pass2", "top1_flip_rate", "wrong_to_right",
        "right_to_wrong", "mean_delta_p", "kl_p2_p1", "cos_h_p1_p2",
        "rel_drift_h_p1_p2", "read_weights_mean", "pass2_alpha",
    }

    for arm in ("D8", "L2", "Read_v1", "Best_Combo"):
        cfg = build_arm_config(arm, d_model=128, seq_len=32, vocab_size=128)
        m = _make_model(cfg)
        if cfg.delayed_loop:
            _train_steps(m, idx, targets, steps=1)
            m.set_loop_active(True)
        _train_steps(m, idx, targets, steps=2)
        m.eval()

        diag = m.forward_diagnostics(idx, targets, token_bytes=token_bytes)
        assert set(diag.keys()) == expected_keys
        assert diag["bpb_pass1"] > 0 and diag["bpb_pass2"] > 0
        assert 0.0 <= diag["top1_flip_rate"] <= 1.0
        assert 0.0 <= diag["wrong_to_right"] <= 1.0
        assert 0.0 <= diag["right_to_wrong"] <= 1.0
        assert diag["kl_p2_p1"] >= 0.0
        assert -1.01 <= diag["cos_h_p1_p2"] <= 1.01
        assert diag["rel_drift_h_p1_p2"] >= 0.0
        if cfg.read_mode != "none":
            assert isinstance(diag["read_weights_mean"], list) and len(diag["read_weights_mean"]) == 3
            assert abs(sum(diag["read_weights_mean"]) - 1.0) < 1e-4
        else:
            assert diag["read_weights_mean"] is None
        if cfg.delayed_loop:
            assert isinstance(diag["pass2_alpha"], float)
        else:
            assert diag["pass2_alpha"] is None

    # Interventions & variable loop_reps_override on Read_v1 & L2_NormLoRA
    for arm in ("Read_v1", "L2_NormLoRA"):
        cfg = build_arm_config(arm, d_model=128, seq_len=32, vocab_size=128)
        m = _make_model(cfg)
        _train_steps(m, idx, targets, steps=2)
        m.eval()
        with torch.no_grad():
            ref = m(idx)
            torch.testing.assert_close(m.forward_eval(idx, intervention="normal"), ref)
            torch.testing.assert_close(m.forward_eval(idx, loop_reps_override=2), ref)
            for iv in ("off", "shuffle", "static"):
                out_iv = m.forward_eval(idx, intervention=iv)
                assert out_iv.shape == ref.shape
                loss_iv = m.forward_eval(idx, targets, intervention=iv, loss_reduction="mean")
                assert loss_iv.ndim == 0 and torch.isfinite(loss_iv)
                loss_none = m.forward_eval(idx, targets, intervention=iv, loss_reduction="none")
                assert loss_none.shape == (idx.numel(),)
            for r in (1, 2, 3, 4):
                out_r = m.forward_eval(idx, loop_reps_override=r)
                assert out_r.shape == ref.shape and torch.isfinite(out_r).all()

    # Checkpoint save / load round-trip on Best_Combo
    cfg_bc = build_arm_config("Best_Combo", d_model=128, seq_len=32, vocab_size=128)
    m_orig = _make_model(cfg_bc)
    _train_steps(m_orig, idx, targets, steps=1)
    m_orig.set_loop_active(True)
    _train_steps(m_orig, idx, targets, steps=2)
    m_orig.eval()
    sd_bc = {k: v.clone() for k, v in m_orig.state_dict().items()}

    with torch.device("meta"):
        m_loaded = GPT(GPTConfig(**vars(cfg_bc)))
    m_loaded.to_empty(device="cpu")
    m_loaded.init_weights()
    m_loaded.load_state_dict(sd_bc, strict=True, assign=True)
    m_loaded.set_loop_active(True)
    m_loaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(m_orig(idx), m_loaded(idx))


def test_dynamo_trace_delayed_loop_and_flex_doc_mask():
    """Verify TorchDynamo (torch.compile dynamic=False) traces DelayedRec switch and flex doc mask."""
    idx = torch.randint(1, 128, (2, 16))
    idx[:, 0] = 0
    idx[:, 8] = 0
    targets = torch.randint(0, 128, (2, 16))

    cfg = build_arm_config(
        "Best_Combo", d_model=128, seq_len=32, vocab_size=128,
        bos_token_id=0, use_flex_doc_mask=True, window_pattern="SL",
    )
    m = _make_model(cfg)
    compiled = torch.compile(m, dynamic=False, backend="eager")

    loss1 = compiled(idx, targets)
    loss1.backward()
    m.zero_grad(set_to_none=True)

    m.set_loop_active(True)
    loss2 = compiled(idx, targets)
    loss2.backward()
    assert m.pass2_alpha.grad is not None

    # Verify _build_doc_masks does not cause graph breaks inside the transformer body
    exp = torch._dynamo.explain(m)(idx, targets)
    assert not any("create_block_mask" in str(r) or "NestedUserFunction" in str(r) for r in exp.break_reasons), (
        f"Unexpected flex_attention graph break: {exp.break_reasons}"
    )
    assert exp.graph_count <= 2, f"Expected <=2 graphs with @torch.compiler.disable entry mask, got {exp.graph_count}"


# -----------------------------------------------------------------------------
# 9. Low-Rank Init, 1/sqrt(rank) Scaling, Optimizer LRs & Phase 2B Arms
# -----------------------------------------------------------------------------
def test_lowrank_init_scaling_optimizer_lrs_and_phase2b_arms():
    # 1. Verify fan_in=n_embd init bound (1/sqrt(384) ~= 0.051, NOT 1/sqrt(16) = 0.25) on loop_lora_a & read_w_a
    d_model = 384
    rank = 16
    bound = 1.0 / math.sqrt(d_model)
    cfg_bc = build_arm_config("Best_Combo", d_model=d_model, seq_len=32, vocab_size=256)
    m_bc = _make_model(cfg_bc, seed=123)
    assert m_bc.read_w_a.abs().max().item() <= bound + 1e-6
    assert m_bc.read_w_a.abs().max().item() > bound * 0.5
    assert m_bc.read_w_b.abs().max().item() == 0.0
    for p_a in m_bc.loop_lora_a.values():
        assert p_a.abs().max().item() <= bound + 1e-6
        assert p_a.abs().max().item() > bound * 0.5
    for p_b in m_bc.loop_lora_b.values():
        assert p_b.abs().max().item() == 0.0

    # 2. Verify exact 1/sqrt(rank) output scaling in Block.forward (mlp_lora) and _compute_read (conditioned)
    cfg_lora = build_arm_config("Read_XSA_LoRA_v2", d_model=128, seq_len=32, vocab_size=128)
    m_lora = _make_model(cfg_lora, seed=7)
    block = m_lora.transformer.h[2]
    x = torch.randn(2, 8, 128)
    head_dim = 128
    cos = torch.ones(1, 8, 1, head_dim // 2)
    sin = torch.zeros(1, 8, 1, head_dim // 2)
    lora_a = torch.randn(128, rank) * 0.1
    lora_b = torch.randn(rank, 128) * 0.1
    with torch.no_grad():
        out_no_lora = block(x, None, (cos, sin), (-1, 0), None, mlp_lora=None)
        out_with_lora = block(x, None, (cos, sin), (-1, 0), None, mlp_lora=(lora_a, lora_b))
        # Block applies attn first (c_proj is zero-init -> x unchanged after attn), then norm(x) -> mlp + scaled lora
        x_mlp_in = F.rms_norm(x, (128,))
        expected_delta = ((x_mlp_in @ lora_a) @ lora_b) * (rank ** -0.5)
        torch.testing.assert_close(out_with_lora - out_no_lora, expected_delta, atol=1e-5, rtol=1e-5)

    # Conditioned read scaling check: doubling read_w_b scales q_t linearly with factor rank**-0.5
    cfg_cond = build_arm_config("Best_Combo", d_model=128, seq_len=32, vocab_size=128)
    m_cond = _make_model(cfg_cond, seed=9)
    with torch.no_grad():
        m_cond.read_bias.zero_()
        m_cond.read_w_a.normal_(std=0.1)
        m_cond.read_w_b.normal_(std=0.1)
        h_a, h_b, h_last = torch.randn(2, 6, 128), torch.randn(2, 6, 128), torch.randn(2, 6, 128)
        _, w_actual = m_cond._compute_read(h_a, h_b, h_last)
        H = torch.stack([h_a, h_b, h_last], dim=-2)
        K = F.rms_norm(H.float(), (128,), eps=1e-6)
        q_expected = ((F.rms_norm(h_last.float(), (128,), eps=1e-6) @ m_cond.read_w_a.float()) @ m_cond.read_w_b.float()) * (rank ** -0.5)
        w_expected = F.softmax((K * q_expected.unsqueeze(-2)).sum(dim=-1) / math.sqrt(128), dim=-1)
        torch.testing.assert_close(w_actual, w_expected, atol=1e-6, rtol=1e-6)

    # 3. Verify setup_optimizer LR ratios (preserving Read_v1 convex read_q/read_bias, lowering lora/read_w_a/b/loop_norm)
    dmodel_lr_scale = (d_model / 768.0) ** -0.5
    unemb_lr = 0.002
    scalar_lr = 0.125

    def _lr_for_param(opt, param):
        for g in opt.param_groups:
            if any(p is param for p in g["params"]):
                return g["lr"], g["weight_decay"]
        raise AssertionError("Parameter not found in optimizer")

    opt_bc = m_bc.setup_optimizer(unembedding_lr=unemb_lr, scalar_lr=scalar_lr)
    lr_wa, wd_wa = _lr_for_param(opt_bc, m_bc.read_w_a)
    lr_wb, wd_wb = _lr_for_param(opt_bc, m_bc.read_w_b)
    lr_la, wd_la = _lr_for_param(opt_bc, next(iter(m_bc.loop_lora_a.values())))
    lr_norm, wd_norm = _lr_for_param(opt_bc, m_bc.loop_norm_attn[0])
    assert lr_wa == pytest.approx(unemb_lr * 0.25 * dmodel_lr_scale) and wd_wa == 0.01
    assert lr_wb == pytest.approx(unemb_lr * 0.25 * dmodel_lr_scale) and wd_wb == 0.01
    assert lr_la == pytest.approx(unemb_lr * 0.25 * dmodel_lr_scale) and wd_la == 0.01
    assert lr_norm == pytest.approx(scalar_lr * 0.005 * dmodel_lr_scale) and wd_norm == 0.0

    # Verify convex Read_XSA keeps Read_v1's exact read_q & read_bias LRs
    m_rx = _make_model(build_arm_config("Read_XSA", d_model=d_model, seq_len=32, vocab_size=256), seed=5)
    opt_rx = m_rx.setup_optimizer(unembedding_lr=unemb_lr, scalar_lr=scalar_lr)
    lr_rq, wd_rq = _lr_for_param(opt_rx, m_rx.read_q)
    lr_rb, wd_rb = _lr_for_param(opt_rx, m_rx.read_bias)
    assert lr_rq == pytest.approx(scalar_lr * 0.05 * dmodel_lr_scale) and wd_rq == 0.01
    assert lr_rb == pytest.approx(scalar_lr * 0.1 * dmodel_lr_scale) and wd_rb == 0.0

    # 4. Forward/backward + diagnostics + all 4 interventions on all 3 Phase 2B arms
    idx = torch.randint(1, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))
    token_bytes = torch.ones(128, dtype=torch.int32)
    token_bytes[0] = 0
    for arm in ("Read_XSA", "Read_XSA_LoRA_v2", "Read_XSA_Delay"):
        cfg = build_arm_config(arm, d_model=128, seq_len=32, vocab_size=128)
        m = _make_model(cfg, seed=11)
        if cfg.delayed_loop:
            _train_steps(m, idx, targets, steps=1)
            m.set_loop_active(True)
        _train_steps(m, idx, targets, steps=2)
        m.eval()
        diag = m.forward_diagnostics(idx, targets, token_bytes=token_bytes)
        assert isinstance(diag["read_weights_mean"], list) and len(diag["read_weights_mean"]) == 3
        assert abs(sum(diag["read_weights_mean"]) - 1.0) < 1e-4
        assert (diag["pass2_alpha"] is not None) == cfg.delayed_loop
        with torch.no_grad():
            for iv in ("normal", "off", "shuffle", "static"):
                loss_iv = m.forward_eval(idx, targets, intervention=iv)
                assert torch.isfinite(loss_iv)


