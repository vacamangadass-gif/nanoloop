"""
Experiment arm configurations for nanochat-loop v2.

Defines the 14 experimental arms spanning v1 baselines/controls, v2 mechanisms,
and Phase 2B clean combinations, all using head_dim=128
(n_head = n_kv_head = d_model // 128), backout_mode="off"
(to avoid depth 5 vs 7 mid_sub confounds), and bos_smear_fix=True.
"""

from nanochat.gpt import GPTConfig

SUPPORTED_ARMS = (
    "D8",
    "D12",
    "L2",
    "Static",
    "Read_v1",
    "VE_ctrl",
    "D8more",
    "L2_NormLoRA",
    "L2_XSA",
    "DelayedRec",
    "Best_Combo",
    "Read_XSA",
    "Read_XSA_LoRA_v2",
    "Read_XSA_Delay",
)

LOOP_PRESETS: dict[str, dict] = {
    "gpt2_loop_d1024": {
        "n_layer": 20,
        "n_embd": 1024,
        "n_head": 8,
        "n_kv_head": 8,
        "loop_start": 2,
        "loop_len": 8,
        "loop_reps": 2,
        "read_mode": "convex",
        "xsa_layers": "16,17,18,19",
        "ve_mode": "shared",
        "backout_mode": "off",
        "bos_smear_fix": True,
    },
}


def build_loop_preset_config(
    preset: str,
    vocab_size: int = 32768,
    sequence_len: int = 2048,
    window_pattern: str = "L",
    bos_token_id: int = 0,
    use_flex_doc_mask: bool = False,
) -> GPTConfig:
    """Build a production GPTConfig for a named loop preset (e.g. 'gpt2_loop_d1024')."""
    if preset not in LOOP_PRESETS:
        raise ValueError(f"Unknown loop preset '{preset}'. Expected one of: {tuple(LOOP_PRESETS.keys())}")
    spec = LOOP_PRESETS[preset]
    return GPTConfig(
        sequence_len=sequence_len,
        vocab_size=vocab_size,
        window_pattern=window_pattern,
        bos_token_id=bos_token_id,
        use_flex_doc_mask=use_flex_doc_mask,
        **spec,
    )


def build_arm_config(
    arm: str,
    d_model: int = 384,
    seq_len: int = 512,
    vocab_size: int = 8192,
    bos_token_id: int = 0,
    use_flex_doc_mask: bool = False,
    window_pattern: str = "L",
) -> GPTConfig:
    """Build a GPTConfig for one of the 14 nanochat-loop v2 experimental arms."""
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unknown arm '{arm}'. Expected one of: {SUPPORTED_ARMS}")
    assert d_model >= 128 and d_model % 128 == 0, f"d_model must be a positive multiple of 128, got {d_model}"

    n_head = d_model // 128
    base = dict(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_head=n_head,
        n_kv_head=n_head,
        n_embd=d_model,
        window_pattern=window_pattern,
        backout_mode="off",
        bos_smear_fix=True,
        bos_token_id=bos_token_id,
        use_flex_doc_mask=use_flex_doc_mask,
    )

    if arm in ("D8", "D8more"):
        return GPTConfig(
            **base,
            n_layer=8,
            loop_start=-1,
            loop_len=0,
            loop_reps=1,
        )

    if arm == "D12":
        return GPTConfig(
            **base,
            n_layer=12,
            loop_start=-1,
            loop_len=0,
            loop_reps=1,
        )

    # All looped arms share the 2 + 4x2 + 2 topology (8 physical -> 12 logical blocks)
    loop_base = dict(
        **base,
        n_layer=12,
        loop_start=2,
        loop_len=4,
        loop_reps=2,
    )

    if arm == "L2":
        return GPTConfig(**loop_base)

    if arm == "Static":
        return GPTConfig(**loop_base, read_mode="static")

    if arm == "Read_v1":
        return GPTConfig(**loop_base, read_mode="convex")

    if arm == "VE_ctrl":
        return GPTConfig(**loop_base, ve_mode="none_pass2")

    if arm == "L2_NormLoRA":
        return GPTConfig(**loop_base, loop_norm_gains=True, loop_lora_rank=16)

    if arm == "L2_XSA":
        return GPTConfig(**loop_base, xsa_layers="8,9,10,11")

    if arm == "DelayedRec":
        return GPTConfig(**loop_base, delayed_loop=True)

    if arm == "Best_Combo":
        return GPTConfig(
            **loop_base,
            read_mode="conditioned",
            read_rank=16,
            xsa_layers="8,9,10,11",
            loop_norm_gains=True,
            loop_lora_rank=16,
            delayed_loop=True,
        )

    if arm == "Read_XSA":
        return GPTConfig(
            **loop_base,
            read_mode="convex",
            xsa_layers="8,9,10,11",
        )

    if arm == "Read_XSA_LoRA_v2":
        return GPTConfig(
            **loop_base,
            read_mode="convex",
            xsa_layers="8,9,10,11",
            loop_lora_rank=16,
        )

    if arm == "Read_XSA_Delay":
        return GPTConfig(
            **loop_base,
            read_mode="convex",
            xsa_layers="8,9,10,11",
            delayed_loop=True,
        )

    raise AssertionError(f"Unhandled arm: {arm}")
