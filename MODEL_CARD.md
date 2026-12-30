# Model Card — `gpt2_loop_d1024` (NanoLoop `Read_XSA`)

## Model Summary

`gpt2_loop_d1024` is a **419.43M-parameter** weight-tied recurrent language model built on [karpathy/nanochat](https://github.com/karpathy/nanochat) using the NanoLoop **`Read_XSA`** architecture (`2 + 8×2 + 2`: `12` unique physical Transformer blocks executed as `20` logical layers). It reduces total parameter count by **35.9%** relative to an untied 20-layer `d = 1024` baseline (`654.31M` params) while preserving 20-layer depth via:

- **Shared Pass-2 Value Embeddings (`ve_mode = "shared"`)** across `6` alternating Value Embedding layers (`1, 3, 5, 7, 9, 11`).
- **Pure-Convex Norm-Matched Cross-Loop Read Gate (`read_mode = "convex"`)** at Pass-2 entry (logical layer `10`), routing RMS-normalized Pass-1 taps (`logical layers 1, 5, 9`) with only `1,027` learned parameters (`read_q` + `read_bias`).
- **Zero-Copy GQA Exclusive Self-Attention (`XSA`)** on the final four logical layers (`16, 17, 18, 19`), projecting attention outputs orthogonal to unit-normalized value vectors (`+0` parameters).
- **Boundary-Safe Bigram Smear (`bos_smear_fix = True`)** and `backout_mode = "off"`.

Two checkpoints are released under tag `v1.0.0`:
1. **Base (`step 22888`)** — pretrained on `12.00B` (`11,999,903,744`) tokens of ClimbMix-400B.
2. **Chat SFT (`step 934`)** — supervised fine-tuned on `SmolTalk` + `MMLU` + `GSM8K`.

---

## Architecture & Parameter Breakdown

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical derivations and implementation details in [`nanochat/gpt.py`](nanochat/gpt.py) and [`nanochat/loop_configs.py`](nanochat/loop_configs.py).

| Hyperparameter / Component | Value |
|---|---|
| Preset | `gpt2_loop_d1024` |
| Topology | `2 + 8×2 + 2` (`12` physical blocks $\to$ `20` logical layers) |
| Hidden Size (`n_embd`) | `1,024` |
| Attention Heads (`n_head` / `n_kv_head`) | `8` / `8` (`head_dim = 128`, RoPE `base = 100,000`, QK RMSNorm $\times 1.2$) |
| Context & Window Pattern | `sequence_len = 2,048`, `window_pattern = "L"` (full causal) |
| Vocabulary & Tokenizer | `vocab_size = 32,768` (RustBPE, `bos_token_id = 32759`) |
| Loop Controls | `read_mode = "convex"`, `xsa_layers = "16,17,18,19"`, `ve_mode = "shared"`, `backout_mode = "off"`, `bos_smear_fix = True` |
| Compute / Token | `2,214,598,416` FLOPs/token (`2.215B`) |

### Exact Parameter Breakdown (`419,432,069` Total)

| Tensor Group | Parameters | Notes |
|---|---:|---|
| Token Embedding (`wte`) | `33,554,432` | `32,768 × 1,024` |
| Output Projection (`lm_head`, untied) | `33,554,432` | `1,024 × 32,768`, fp32 logit softcap `15.0` |
| Value Embeddings (`value_embeds`) | `201,326,592` | `6` physical VE layers (`1, 3, 5, 7, 9, 11`) |
| Transformer Matrices (`transformer.h`) | `150,995,520` | `12` physical blocks + `6` VE gates |
| Per-layer & Smear Scalars | `66` | `20` `resid_lambdas` + `20` `x0_lambdas` + `24` `smear_gate` + `smear_lambda` + frozen `backout_lambda` |
| Loop Routing (`read_q` + `read_bias`) | `1,027` | `1,024` query + `3` bias |
| **Total Parameters** | **`419,432,069`** | **`-35.90%`** vs dense 20L equivalent (`654,312,450`) |

---

## Training Budget & Hyperparameters

### Base Pretraining (`scripts/base_train.py`)

- **Hardware & Precision**: Single `NVIDIA A100-SXM4-40GB` (`39.5 GiB`), `BF16` (`fp8 = False`, `use_flex_doc_mask = False`).
- **Dataset**: NVIDIA ClimbMix-400B (`280` training shards + `shard_06542` validation shard).
- **Schedule & Batching**: `22,888` steps, `total_batch_size = 524,288` tokens (`device_batch_size = 8`, `grad_accum = 32`), `11,999,903,744` tokens trained (`1` epoch).
- **Optimizer (`MuonAdamW`)**: `embedding_lr = 0.3`, `unembedding_lr = 0.008`, `matrix_lr = 0.02`, `scalar_lr = 0.5`, base `weight_decay = 0.28` scaled to `0.030829` using the actual `12B` horizon (`compute_scaled_weight_decay`), `warmup_steps = 40`, `warmdown_ratio = 0.65`, `final_lr_frac = 0.05`.
- **Runtime & Utilization**: `144,069.10 s` (`40.02 h`) pure train time, `157,990.39 s` (`43.89 h`) total wall time, `56.28%` final MFU (`59.23%` mean across logged checkpoints, range `56.13%–61.81%`).

### Chat Supervised Fine-Tuning (`scripts/chat_sft.py`)

- **Mixture**: `SmolTalk` (`train`) + `MMLU` (`3` epochs) + `GSM8K` (`4` epochs), `device_batch_size = 8`, `1` epoch (`934` steps).
- **Optimization**: Warm-started from Base optimizer momentum (`load_optimizer = 1`), `init_lr_frac = 0.8`, `warmup_ratio = 0.0`, `warmdown_ratio = 0.5`, `final_lr_frac = 0.0`, `weight_decay = 0.0`.

---

## Evaluation Results

| Checkpoint | Step | Tokens | `val_bpb` | `CORE` (22 Tasks) | Notes |
|---|---:|---:|---:|---:|---|
| **Base** | `22,888` | `11,999,903,744` | **`0.745026`** | **`0.244235`** | `95.2%` of GPT-2 124M `0.2565`; step `22,500` `val_bpb = 0.746192` |
| **Chat SFT** | `934` | `1` epoch SFT mix | **`0.299034`** | — | Evaluated over `20,971,520` tokens; `ChatCORE` not stored in `meta_000934.json` |

### Selected Per-Task Centered CORE Scores (Base Step `22,888`)

| Task | Centered Score | Task | Centered Score |
|---|---:|---|---:|
| `arc_easy` | `0.5893` | `hellaswag` | `0.3547` |
| `piqa` | `0.5040` | `coqa` | `0.2760` |
| `bigbench_cs_algorithms` | `0.4440` | `winograd` | `0.2601` |
| `bigbench_qa_wikidata` | `0.4320` | `copa` | `0.2600` |
| `lambada_openai` | `0.4260` | `arc_challenge` | `0.1920` |
| `squad` | `0.4040` | `openbook_qa` | `0.1840` |

Complete 22-task scores and step-by-step curves are recorded in [`results/summary_metrics.json`](results/summary_metrics.json) and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Release Assets & SHA256 Checksums (`v1.0.0`)

Use [`scripts/download_weights.py`](scripts/download_weights.py) to fetch and verify the checkpoints into `$NANOCHAT_BASE_DIR` (defaults to `~/.cache/nanochat`):

```bash
python -m scripts.download_weights --variant all
```

| Release Filename | Local Cache Path (`$NANOCHAT_BASE_DIR/...`) | Size (Bytes) | SHA256 Checksum |
|---|---|---:|---|
| `model_022888.pt` | `base_checkpoints/gpt2_loop_d1024/model_022888.pt` | `1,208,003,428` | `c4ed8cb59fd983ad89cc77d871e1072a8d87286da0a5bf1dccaf22b24c907ea8` |
| `meta_022888.json` | `base_checkpoints/gpt2_loop_d1024/meta_022888.json` | `2,012` | `7ecc45281b41349713b6f11ccbe93580f5c17148ab994fc99f318ac6e48e9b82` |
| `model_000934.pt` | `chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt` | `1,208,003,428` | `69cf9f63084ff8e04dfa6cd914599225a1bb05285d51bab3da0d357a6091ad2c` |
| `meta_000934.json` | `chatsft_checkpoints/gpt2_loop_d1024/meta_000934.json` | `1,213` | `f066b060a8a3ee654a30bcbac28f2271bffe8d7d5db3bc1257fbda7a4e726405` |
| `tokenizer.pkl` | `tokenizer/tokenizer.pkl` | `412,126` | `ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2` |
| `token_bytes.pt` | `tokenizer/token_bytes.pt` | `132,649` | `0bae8cf2ec0dc77c382412f9eb4ed74681d38f6453b1f378d8251ea32192844d` |
| `metrics_history.jsonl` | *(mirrored in `results/gpt2_loop_d1024_metrics_history.jsonl`)* | `19,342` | `3c8f8e71ec8523a0e63a53c8f7999ad325af25f62aba816ad15e5178554ac705` |

---

## Inference Usage

### CLI Chat (`scripts/chat_cli.py`)

```bash
python -m scripts.download_weights --variant sft
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024
```

### Python API (`nanochat.checkpoint_manager` + `nanochat.engine`)

```python
from nanochat.common import autodetect_device_type, compute_init
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

_, _, _, _, device = compute_init(autodetect_device_type())
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag="gpt2_loop_d1024")
engine = Engine(model, tokenizer)

prompt_tokens = [
    tokenizer.get_bos_token_id(),
    tokenizer.encode_special("<|user_start|>"),
    *tokenizer.encode("Summarize how weight-tied Transformer loops save parameters."),
    tokenizer.encode_special("<|user_end|>"),
    tokenizer.encode_special("<|assistant_start|>"),
]

results, _ = engine.generate_batch(
    prompt_tokens,
    num_samples=1,
    max_tokens=128,
    temperature=0.6,
    top_k=50,
)
print(tokenizer.decode(results[0][len(prompt_tokens):]))
```

---

## Limitations & Intended Use

- **Scale & Knowledge Ceiling**: With `419.43M` parameters (`184.55M` non-embedding scaling parameters) trained on `12B` tokens, `gpt2_loop_d1024` is a research/educational GPT-2-class model (`CORE = 0.2442`, `95.2%` of GPT-2 124M `0.2565`). It will exhibit factual hallucinations, arithmetic errors outside calculator tool invocations, and limited reasoning depth on complex prompts.
- **Unlogged SFT Benchmarks**: `meta_000934.json` confirms final Chat SFT `val_bpb = 0.299034` (`step 934`), while `ChatCORE` task accuracies and sample transcripts were not saved to disk. Run `python -m scripts.chat_eval -i sft -g gpt2_loop_d1024` to evaluate SFT downstream tasks locally.
- **Alignment & Safety**: The released SFT model is trained solely on public academic mixtures (`SmolTalk`, `MMLU`, `GSM8K`) without RLHF/DPO safety alignment or toxicity filtering. Do not deploy without application-specific evaluation and guardrails.
- **Context & Masking**: Pretrained with `sequence_len = 2,048` and `use_flex_doc_mask = False` (while `bos_smear_fix = True` prevents cross-document embedding smear at `<|bos|>` boundaries).
- **License**: Released under the [MIT License](LICENSE).
