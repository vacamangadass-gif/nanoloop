<div align="center">

# NanoLoop (`Read_XSA`)

**Weight-Tied Recurrent Transformers with Pure-Convex Cross-Loop Read & Exclusive Self-Attention**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.9.1](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C.svg)](https://pytorch.org/)
[![Based on nanochat](https://img.shields.io/badge/Built%20on-karpathy%2Fnanochat-black.svg)](https://github.com/karpathy/nanochat)
[![Release v1.0.0](https://img.shields.io/badge/Weights-v1.0.0-0D9488.svg)](https://github.com/vacamangadass-gif/nanoloop/releases/tag/v1.0.0)

[English](README.md) · [简体中文](README_zh.md) · [Architecture](docs/ARCHITECTURE.md) · [Experiments (27 Runs + 12B)](docs/EXPERIMENTS.md) · [Model Card](MODEL_CARD.md)

</div>

---

NanoLoop is an open-source research and production codebase built on [karpathy/nanochat](https://github.com/karpathy/nanochat) investigating how **weight-tied middle-layer recurrence** (`P + L×2 + C`) can recover the quality of full Transformer depth with **29%–36% fewer parameters** — and scale cleanly from controlled ablations to a **419.43M-parameter, 12B-token GPT-2-class model (`gpt2_loop_d1024`)**.

Across **27 controlled single-GPU ablations** (`d = 384 → 512`, `seq = 512 → 2048`) and a **12B-token production run** (`12 → 20` logical layers, `d = 1024`), our winning **`Read_XSA`** design pairs:
1. **Shared Pass-2 Value Embeddings (`ve_mode = "shared"`)** — re-injecting token-level Value Embeddings across passes at `+0` parameter cost, doubling Pass-2 refinement (`2.05×` $\Delta\text{bpb}$).
2. **Pure-Convex Norm-Matched Read Gate (`read_mode = "convex"`)** — routing RMS-normalized Pass-1 taps (`[h_pre, h_mid, h_p1]`) into Pass 2 via softmax weights (`+d + 3` params), spontaneously pruning the mid-loop tap to zero across all seeds to form a `[0.389, 0, 0.611]` two-tap boundary highway.
3. **Zero-Copy GQA Exclusive Self-Attention (`XSA`)** — projecting attention outputs orthogonal to unit-normalized value vectors on the final four logical layers (`+0` params), cutting cross-document attention bleed by `~30%` and amplifying Read content-routing sensitivity by `2.74×`.

<p align="center">
  <img src="assets/figures/architecture_read_xsa.png" alt="NanoLoop Read_XSA Architecture" width="98%">
</p>

<p align="center">
  <img src="assets/figures/prod_gpt2_loop_d1024_curves.png" alt="Production gpt2_loop_d1024 12B Training Curves" width="98%">
</p>

---

## Headline Results

### Production `gpt2_loop_d1024` (`12 → 20` Logical Layers, `419.43M` Params, `12B` Tokens)

Pretrained on `11.9999B` tokens of ClimbMix-400B (`V = 32,768`, `seq = 2,048`) on a single `NVIDIA A100-SXM4-40GB` (`BF16`), then fine-tuned with Chat SFT (`SmolTalk` + `MMLU ×3` + `GSM8K ×4`):

| Stage | Config / Budget | Total Params (vs Dense 20L) | Final `val_bpb` | `CORE` (22 Tasks) | MFU | Train / Wall Time |
|---|---|---|---:|---:|---:|---:|
| **Base Pretraining** | `2 + 8×2 + 2`, `d = 1024`, `12.00B` tok (`22,888` steps) | `419.43M` (**`-35.9%`** vs `654.31M`) | **`0.745026`** | **`0.244235`** *(`95.2%` of GPT-2 124M `0.2565`)* | `56.28%` final *(mean `59.23%`)* | `40.02 h` / `43.89 h` |
| **Chat SFT** | `SmolTalk + MMLU + GSM8K` (`step 934`) | `419.43M` (`loop_params = 1,027`) | **`0.299034`** | — | — | — |

> *Note*: `meta_000934.json` records final SFT `val_bpb = 0.299034`; `ChatCORE` and sample stdout were not persisted in the saved checkpoint metadata. Users can run `python -m scripts.chat_eval -i sft -g gpt2_loop_d1024` locally on the downloaded weights.

### 27-Run Controlled Ablation & 3-Seed Scaling Highlights (`A100-40GB`, ClimbMix `V = 8192`)

- **Strong 3-seed recovery at `d = 512, seq = 2048, 600M` tok (`seeds = [42, 137, 3407]`)**:
  - **`Read_XSA`** (`50.33M` params, `29.4%` fewer than `71.30M`-param `D12`) recovers **`62.44%` (`val_bpb = 1.006222 ± 0.000442`)** and **`63.78%` (`heldout_bpb = 0.972033 ± 0.000750`)** of the `D8 → D12` doc-isolated gap, beating vanilla looping `L2` on **3/3 seeds across all 4 metrics** while running **`143.9s` (`-6.3%`) faster than `D12`**.
  - On standard unmasked `seq = 2048` evaluation (`*_flat`), **`Read_XSA` reaches `93.93%` (`val_flat = 1.023843`) and `96.40%` (`heldout_flat = 0.990483`) of `D12`** (beating `D12` outright on `seed=137`), cutting cross-document bleed by **`30.7%` vs `D12`** and **`29.9%` vs `D8more`**.
- **Iso-FLOP comparison vs `D8more` (`872.7M` tokens, `+45.5%` more data)**: `Read_XSA` ties `D8more` on doc-isolated `heldout_bpb` (`0.972033` vs `0.971980`), runs **`133.1s` (`-5.9%`) faster** with **`31.3%` fewer tokens**, and **beats `D8more` on 3/3 seeds on flat eval** (`-0.007211 val_flat`, `-0.007344 heldout_flat`).
- **Positive scaling & mechanistic proof**: Scaling from `(d=384, seq=512)` to `(d=512, seq=2048)` raises `Read_XSA` doc-isolated recovery by `+8.0 / +9.2 pp` and widens its flat-eval margin over `D8more` by `5.2×–14.0×`. Logit Lens shows Pass 2 repairs **`17.53%`** wrong-to-right vs `3.17%` right-to-wrong (**`5.53×` repair ratio**, `Δbpb = -0.3348`), and causal Read interventions degrade monotonically on 3/3 seeds (`normal < shuffle [+0.0110] < static [+0.0450] < off [+0.0743]`).

Full per-seed tables, paired statistics, and Phase 0–3 figures are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`results/summary_metrics.json`](results/summary_metrics.json).

---

## Quickstart

### 1. Environment Setup (`uv`)

```bash
git clone https://github.com/vacamangadass-gif/nanoloop.git
cd nanoloop

# Choose CUDA GPU or CPU/MPS environment
uv sync --extra gpu --group dev   # CUDA 12.8 (A100/H100/RTX)
# uv sync --extra cpu --group dev # CPU / Apple Silicon
source .venv/bin/activate
```

### 2. Download Released `gpt2_loop_d1024` Weights & Chat via CLI

[`scripts/download_weights.py`](scripts/download_weights.py) downloads the tokenizer and Base / SFT checkpoints from GitHub Releases into `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`) and verifies SHA256 checksums:

```bash
# Preview download plan without network transfer
python -m scripts.download_weights --dry-run

# Download Chat SFT weights + tokenizer (or use --variant all / --variant base)
python -m scripts.download_weights --variant sft

# Interactive chat (or single-turn with -p)
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024 -p "Explain why the sky is blue."
```

### 3. Training, Evaluation & Colab Notebooks

- **Production `12B` pretraining & SFT** ([`scripts/base_train.py`](scripts/base_train.py), [`scripts/chat_sft.py`](scripts/chat_sft.py)):
  ```bash
  python -m nanochat.dataset -n 280 -w 8
  python -m scripts.tok_train
  python -m scripts.base_train \
    --loop-preset gpt2_loop_d1024 --window-pattern L \
    --target-tokens 12000000000 --total-batch-size 524288 \
    --device-batch-size 8 --auto-resume --model-tag gpt2_loop_d1024
  python -m scripts.chat_sft --model-tag gpt2_loop_d1024 --device-batch-size 8
  ```
- **Google Colab Notebooks**:
  - [`notebooks/gpt2_loop_prod.ipynb`](notebooks/gpt2_loop_prod.ipynb) — Resumable `12B` production Base + SFT launcher (auto-detects H100 FP8 vs A100 BF16 with Google Drive sync).
  - [`notebooks/nanochat_loop_A100_v2.ipynb`](notebooks/nanochat_loop_A100_v2.ipynb) — Guarded Phase 0–3 isolated subprocess ablation runner.

### 4. Run CPU Unit & Pipeline Tests

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" pytest -v \
  tests/test_loop_gpt.py tests/test_loop_pipeline.py \
  tests/test_gpt2_loop_prod.py tests/test_download_weights.py
```

---

## What Worked vs. What Didn't

| Mechanism / Choice | Outcome | Quantitative Evidence |
|---|---|---|
| **Shared middle loop (`2 + L×2 + 2`)** | **Worked** | Recovers `47.0%–47.6%` of `D8 → D12` (`d=512`) with `29.4%` fewer params; `12 → 20L` cuts `654.3M → 419.4M` params (`-35.9%`). |
| **Shared Pass-2 Value Embeddings (`ve_mode="shared"`)** | **Worked** | Zero extra params; ablating Pass-2 VE (`VE_ctrl`) hurt `val_bpb` by `+0.002259` and halved Pass-2 Logit Lens refinement (`Δbpb: -0.1943 → -0.0946`). |
| **Pure-convex norm-matched Read (`read_mode="convex"`)** | **Worked** | `+d + 3` params; fixes `tanh` saddle point & depth-scale mismatch; strictly monotonic interventions across 3/3 seeds (`+0.0743` off penalty at `d=512`). |
| **Zero-copy GQA `XSA` (final 4 logical layers)** | **Worked** | `+0` params; `110.5%` superadditive synergy with `Read`, `2.74×` sharper Read shuffle sensitivity, and `~30%` lower cross-doc bleed. |
| **Actual-horizon Muon weight-decay scaling** | **Worked** | Decouples `wd` decay from `12 * scaling_params` using actual `--target-tokens` (`0.28 → 0.03083` at `12B` tokens), preventing over-decay. |
| **`delayed_loop=True` (`DelayedRec`)** | **Didn't Work** | Saved only `-4.5%` wall-clock while forfeiting `71.5%` of `L2`'s BPB gain; shared blocks must co-adapt Pass 1 & Pass 2 from step 0. |
| **`loop_norm_gains=True` (`L2_NormLoRA`)** | **Didn't Work** | Channel-scale multipliers fought parameter-free RMSNorm, $\text{ReLU}^2$, and Muon `wd = 0.10`, collapsing `mean_delta_p` (`0.0513`). |
| **Pass-2 MLP LoRA (`Read_XSA_LoRA_v2`)** | **Unnecessary** | After fixing transposed `fan_in` + `r^-0.5` + LR (`-0.00933 BPB` recovery), leaner `Read_XSA` still beat it on all 4 metrics with `128×` fewer extra params. |

---

## Repository Layout

```text
.
├── README.md                              # English overview & quickstart
├── README_zh.md                           # 简体中文文档
├── MODEL_CARD.md                          # gpt2_loop_d1024 model card & SHA256 checksums
├── LICENSE                                # MIT License
├── pyproject.toml                         # uv / Python 3.10+ project configuration
├── docs/
│   ├── ARCHITECTURE.md                    # Exact math, schedule, Read_XSA & optimizer details
│   └── EXPERIMENTS.md                     # 27-run Phase 0-3 report + 12B production results
├── assets/figures/                        # 300-DPI publication figures
│   ├── architecture_read_xsa.png
│   ├── prod_gpt2_loop_d1024_curves.png
│   ├── ablation_and_scaling.png
│   └── mechanistic_diagnostics.png
├── results/                               # Sanitized production & ablation JSON/JSONL metrics
│   ├── summary_metrics.json
│   ├── gpt2_loop_d1024_metrics_history.jsonl
│   ├── gpt2_loop_d1024_base_meta.json
│   └── gpt2_loop_d1024_sft_meta.json
├── nanochat/                              # Core GPT, Read_XSA, MuonAdamW, Engine & Loop configs
│   ├── gpt.py
│   ├── loop_configs.py
│   ├── engine.py
│   ├── optim.py
│   └── ...
├── scripts/                               # Training, evaluation, plotting & weight download CLIs
│   ├── download_weights.py
│   ├── plot_results.py
│   ├── base_train.py / base_eval.py
│   ├── chat_sft.py / chat_eval.py / chat_cli.py
│   └── loop_prep.py / loop_calibrate.py / loop_train.py / loop_colab.py
├── notebooks/                             # Resumable Google Colab launchers
│   ├── gpt2_loop_prod.ipynb
│   └── nanochat_loop_A100_v2.ipynb
├── tasks/                                 # SFT & ChatCORE task mixtures (SmolTalk, MMLU, GSM8K, ARC, HumanEval)
├── runs/                                  # Reference shell runners
└── tests/                                 # CPU unit & pipeline verification suite
```

---

## License & Acknowledgments

- Released under the [MIT License](LICENSE) (`Copyright (c) 2025 Andrej Karpathy`, `Copyright (c) 2026 NanoLoop Contributors`).
- Built directly upon [**karpathy/nanochat**](https://github.com/karpathy/nanochat) (transformer backbone, `MuonAdamW`, RustBPE tokenizer, `CORE`/`ChatCORE` evaluation harnesses, and `KVCache` engine).

## Citation

```bibtex
@misc{nanoloop2026,
  title  = {NanoLoop: Weight-Tied Recurrent Transformers with Pure-Convex Cross-Loop Read and Exclusive Self-Attention},
  author = {NanoLoop Contributors},
  year   = {2026},
  url    = {https://github.com/vacamangadass-gif/nanoloop}
}
```
