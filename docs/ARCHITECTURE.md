# NanoLoop Architecture (`Read_XSA`)

NanoLoop extends [karpathy/nanochat](https://github.com/karpathy/nanochat) with weight-tied middle-layer recurrence, a pure-convex norm-matched cross-loop Read gate (`read_mode="convex"`), shared Pass-2 Value Embeddings (`ve_mode="shared"`), and zero-parameter Exclusive Self-Attention (`XSA`) on the final four logical layers.

All implementations reside in [`nanochat/gpt.py`](../nanochat/gpt.py), [`nanochat/loop_configs.py`](../nanochat/loop_configs.py), [`nanochat/optim.py`](../nanochat/optim.py), and [`nanochat/engine.py`](../nanochat/engine.py).

---

## 1. Weight-Tied Loop Topology & Execution Schedule

Given total logical depth $n_{\text{layer}}$, loop start index $s = \texttt{loop\_start} \ge 0$, loop body length $L = \texttt{loop\_len} > 0$, and repetition count $R = \texttt{loop\_reps} > 1$ (with $s + LR \le n_{\text{layer}}$), `GPT` allocates only

$$n_{\text{phys}} = n_{\text{layer}} - L(R - 1)$$

unique physical Transformer blocks in `transformer.h` (`Block` instances) and executes them over a deterministic $n_{\text{layer}}$-step schedule $[(\ell, p, r)]$:

| Phase | Logical Layer Index $\ell$ | Physical Block Index $p$ | Pass Index $r$ |
|---|---|---|---|
| **Prelude** | $0, \dots, s - 1$ | $\ell$ | $0$ |
| **Shared Loop** | $s + rL + k \quad (r \in \{0,\dots,R-1\},\; k \in \{0,\dots,L-1\})$ | $s + k$ | $r$ |
| **Coda** | $s + RL, \dots, n_{\text{layer}} - 1$ | $\ell - L(R - 1)$ | $0$ |

### Deployed Topologies

1. **Research Topology (`2 + 4×2 + 2`)** — Phase 0–3 (`d = 384` and `d = 512`):
   - `n_layer = 12`, `loop_start = 2`, `loop_len = 4`, `loop_reps = 2` $\implies$ `n_phys = 8` unique blocks (`29.4%` fewer parameters than dense `D12` at `d = 512`).
   - Full 12-step schedule `(logical_i, phys_i, pass_idx)`:
     `[(0,0,0), (1,1,0), (2,2,0), (3,3,0), (4,4,0), (5,5,0), (6,2,1), (7,3,1), (8,4,1), (9,5,1), (10,6,0), (11,7,0)]`.
2. **Production Preset `gpt2_loop_d1024` (`2 + 8×2 + 2`)** — `d = 1024`, `12B` tokens:
   - `n_layer = 20`, `loop_start = 2`, `loop_len = 8`, `loop_reps = 2` $\implies$ `n_phys = 12` unique blocks (`35.9%` fewer total parameters than dense `20L` at `d = 1024`, `V = 32768`).
   - Full 20-step schedule `(logical_i, phys_i, pass_idx)`:
     - Prelude: `(0,0,0), (1,1,0)`
     - Loop Pass 1: `(2,2,0), (3,3,0), ..., (9,9,0)`
     - Loop Pass 2: `(10,2,1), (11,3,1), ..., (17,9,1)`
     - Coda: `(18,10,0), (19,11,0)`

### Per-Logical-Layer Residual Mixing & KV-Cache Indexing

Although physical blocks `transformer.h[s .. s+L-1]` share weights across passes, two components remain **indexed by logical layer $\ell$** so Pass 1 and Pass 2 maintain distinct state trajectories:

- **Per-logical-layer residual scalars**: `resid_lambdas` and `x0_lambdas` both have length $n_{\text{layer}}$. Before each step $\ell$, the residual stream updates as:
  $$x \leftarrow \lambda_{\text{resid}}[\ell]\, x + \lambda_{x_0}[\ell]\, x_0$$
  where $x_0$ is the post-smear initial embedding and `init_weights()` sets $\lambda_{\text{resid}}[\ell] = 1.15 - \frac{0.10\,\ell}{\max(n_{\text{layer}}-1, 1)}$ and $\lambda_{x_0}[\ell] = 0.20 - \frac{0.15\,\ell}{\max(n_{\text{layer}}-1, 1)}$.
- **Logical-layer KV cache (`KVCache`)**: During autoregressive prefill and $T=1$ decode in [`nanochat/engine.py`](../nanochat/engine.py), `KVCache` allocates `num_layers = n_layer` slots and `CausalSelfAttention.forward` indexes `kv_cache.get_layer_cache(logical_layer_idx)` (advancing `cache_seqlens` only on the final active schedule step `step_idx == len(active_schedule) - 1`). Pass 2 therefore reads/writes its own key/value cache slots without overwriting Pass 1.

---

## 2. Backbone Block & NanoChat Conventions

Each physical `Block` (`CausalSelfAttention` + `MLP`) follows nanochat's pre-norm architecture:

- **Parameter-free RMSNorm**: $\text{norm}(x) = \texttt{F.rms\_norm}(x, (d,))$.
- **RoPE & QK Normalization**: Rotary embeddings use $\text{base} = 100{,}000$, followed by per-head RMSNorm on $q$ and $k$ and an explicit $1.2\times$ sharpening multiplier ($q \leftarrow 1.2\,\text{norm}(q)$, $k \leftarrow 1.2\,\text{norm}(k)$).
- **Attention Head Geometry**: All NanoLoop configurations use `head_dim = 128` (`n_head = n_kv_head = d_model // 128`), while `CausalSelfAttention` supports arbitrary GQA ratios $g = n_{\text{head}} / n_{\text{kv\_head}}$. Attention dispatches to Flash Attention 3 (CUDA BF16/FP8 via `kernels`), PyTorch `flex_attention` (when `block_mask` is supplied), or SDPA fallback.
- **Squared-ReLU MLP**: `c_fc` ($d \to 4d$, bias-free) $\to \max(0, \cdot)^2 \to$ `c_proj` ($4d \to d$, bias-free, zero-initialized).
- **Untied Softcapped Logits**: Final RMSNorm $\to$ `lm_head` (untied from `wte`, vocab padded up to a multiple of `64` and sliced back to `vocab_size`) $\to$ fp32 softcapping $15 \tanh(\text{logits} / 15)$.
- **`backout_mode = "off"`**: Standard nanochat subtracts a cached mid-depth residual ($\lambda_{\text{backout}} x_{\lfloor n_{\text{layer}}/2 \rfloor}$) before the final norm. Because `D8` subtracts layer `4` while `D12` subtracts layer `6` (and looped architectures cross pass boundaries around mid-depth), all NanoLoop arms and `gpt2_loop_d1024` freeze `backout_lambda = 0` (`backout_mode="off"`) to eliminate depth-mismatch confounds.

---

## 3. `BOSSmearFix`: Document-Boundary-Safe Bigram Smear

Nanochat mixes each normalized token embedding $x_{t-1}$ into $x_t$ via a gated bigram residual:

$$g_t = \lambda_{\text{smear}} \cdot \sigma\!\left(W_{\text{smear}}\, x_{t, :24}\right), \qquad W_{\text{smear}} \in \mathbb{R}^{1 \times 24}.$$

In packed multi-document sequences, unmodified smear leaks the final token of document $m$ into the `<|bos|>` token starting document $m+1$. With `bos_smear_fix=True` and `bos_token_id >= 0`, `_embed_and_smear` zeroes the gate whenever the current token is `<|bos|>`:

$$g_t \leftarrow g_t \cdot \mathbb{I}[\text{idx}_t \neq \text{bos\_token\_id}], \qquad x_t \leftarrow x_t + g_t\, x_{t-1}.$$

During $T=1$ KV-cache decoding, `kv_cache.prev_embedding` caches the previous normalized token embedding so `bos_smear_fix` matches full-sequence prefill/training identically.

---

## 4. Shared Pass-2 Value Embeddings (`ve_mode = "shared"`)

Value Embeddings (ResFormer-style) are attached to alternating layers such that the final layer always receives one:

$$\text{has\_ve}(i, n) \iff \left(i \bmod 2 = (n - 1) \bmod 2\right).$$

Because loop lengths $L \in \{4, 8\}$ are even, $(n_{\text{layer}} - n_{\text{phys}}) = L(R - 1)$ is even, guaranteeing exact VE parity invariance at every scheduled step:

$$\text{has\_ve}(\ell, n_{\text{layer}}) = \text{has\_ve}(p, n_{\text{phys}}).$$

In `ve_mode="shared"`, Pass 2 reuses the physical layer's `value_embeds[str(p)]` table and `ve_gate` projection ($W_{\text{ve}} \in \mathbb{R}^{n_{\text{kv\_head}} \times 12}$):

$$g_{\text{ve}} = 3\,\sigma\!\left(W_{\text{ve}}\, x_{:, :, :12}\right) \in (0, 3)^{B \times T \times n_{\text{kv\_head}}}, \qquad v \leftarrow v + g_{\text{ve}} \odot \text{VE}_p(\text{idx}).$$

- **Overhead**: `+0` parameters beyond the $n_{\text{phys}}$ physical blocks (`4` VE tables in `2+4×2+2`; `6` VE tables in `2+8×2+2` at layers `1, 3, 5, 7, 9, 11`).
- **Role**: Disabling Pass-2 VE (`VE_ctrl`, `ve_mode="none_pass2"`) degraded `val_bpb` by `+0.002259` and halved Pass-2 Logit Lens refinement (`Δbpb: -0.1943 -> -0.0946`), establishing that re-injecting shared token-value grounding in Pass 2 doubles iterative refinement.

---

## 5. Pure-Convex Norm-Matched Read Gate (`read_mode = "convex"`)

At the exact boundary entering Pass 2 (`pass_idx == 1` and $\ell = \texttt{read\_entry\_layer} = s + L$), `Read` aggregates three Pass-1 hidden-state taps:

$$\texttt{read\_tap\_layers} = \left(s - 1,\; s + \lfloor L/2 \rfloor - 1,\; s + L - 1\right).$$

- In `2 + 4×2 + 2`: 0-indexed logical taps `(1, 3, 5)` (outputs after 2, 4, and 6 blocks — denoted $h_2, h_4, h_6$ in report prose), injected before logical layer `6`.
- In `gpt2_loop_d1024` (`2 + 8×2 + 2`): 0-indexed logical taps `(1, 5, 9)` (outputs after 2, 6, and 10 blocks — pre-loop, mid-Pass-1, Pass-1-end), injected before logical layer `10`.

Let $H = [h_a, h_b, h_{\text{last}}] \in \mathbb{R}^{B \times T \times 3 \times d}$. In `_compute_read` (evaluated in `fp32`, then cast back to activation dtype):

1. **RMS-normalized keys** (prevents early-layer vs deep-layer magnitude bias):
   $$K_j = \frac{H_j}{\sqrt{\frac{1}{d}\sum_{c=1}^d H_{j,c}^2 + \epsilon}}, \qquad \epsilon = 10^{-6}.$$
2. **Strictly convex softmax routing**:
   $$s_j = b_j + \frac{K_j \cdot q}{\sqrt{d}}, \qquad w = \text{softmax}(s, \text{dim}=-1) \in \Delta^2,$$
   with $b \in \mathbb{R}^3$ initialized to $[-6.0, -6.0, 0.0]$ (initial weights $[0.0025, 0.0025, 0.9950]$, smooth near-identity initialization with no $\tanh(g)$ saddle point) and $q \in \mathbb{R}^d$ initialized to $0$.
3. **Norm-matched reconstruction**:
   $$\text{rms}_{\text{last}} = \sqrt{\frac{1}{d}\sum_{c=1}^d h_{\text{last},c}^2 + \epsilon}, \qquad x_{\text{read}} = \sum_{j=1}^3 w_j \left(K_j \cdot \text{rms}_{\text{last}}\right).$$

- **Parameter cost**: $d + 3$ parameters (`+387` at $d=384$, `+515` at $d=512$, `+1,027` at $d=1024$).
- **Emergent behavior**: Across all 3 seeds at `d=512, seq=2048`, `Read_XSA` spontaneously pruned the mid-loop tap $h_4$ to $< 2 \times 10^{-9}$, converging to `[0.3890 ± 0.0149, ~0, 0.6110 ± 0.0149]` — a clean two-tap boundary skip highway between prelude output and Pass-1 output.

---

## 6. Zero-Copy GQA Exclusive Self-Attention (`XSA`)

On the final four logical layers (`xsa_layers="8,9,10,11"` for 12-layer models; `"16,17,18,19"` for 20-layer `gpt2_loop_d1024` — covering the second half of Pass 2 plus the 2-layer Coda), attention output $y \in \mathbb{R}^{B \times T \times n_{\text{head}} \times D}$ is projected orthogonal to the unit-normalized attention value vector $v \in \mathbb{R}^{B \times T \times n_{\text{kv}} \times D}$ prior to `c_proj`:

$$\hat{v} = \frac{v}{\|v\|_2 + \epsilon} \quad (\epsilon = 10^{-6}, \text{ fp32}), \qquad y_{\text{XSA}} = y - \langle y, \hat{v} \rangle\,\hat{v}.$$

In [`CausalSelfAttention.forward`](../nanochat/gpt.py), $y$ is reshaped zero-copy to $(B, T, n_{\text{kv}}, g, D)$ where $g = n_{\text{head}} / n_{\text{kv}}$, avoiding any `repeat_interleave` memory copy across GQA heads.

- **Parameter cost**: `+0` parameters.
- **Empirical effect**: Prevents trivial self-value / cross-boundary copying, cuts cross-document attention bleed (`flat - doc_iso`) by `~30%` at `seq=2048`, and increases `Read` shuffle sensitivity by `2.74×`.

---

## 7. `FlexAttention` Document Isolation & `torch.compile`

When `use_flex_doc_mask=True` and `bos_token_id >= 0`, `_build_doc_masks` constructs per-batch document IDs `doc_id = (idx == bos_token_id).cumsum(dim=1)` and generates a `BlockMask` via `torch.nn.attention.flex_attention.create_block_mask(..., _compile=False)` decorated with `@torch.compiler.disable`:

$$\text{mask}(b, q, k) = (q \ge k) \land (\text{doc\_id}[b, q] = \text{doc\_id}[b, k]) \land \bigl(\text{win} < 0 \lor (q - k) \le \text{win}\bigr).$$

- Keeping `create_block_mask` outside the Dynamo trace lets `torch.compile(model, dynamic=False)` compile the Transformer backbone with zero `FlexAttention` graph breaks.
- When `flex_attention` is unavailable, `_build_doc_masks` falls back to dense boolean masks for PyTorch SDPA.
- During variable-length `CORE` evaluation (`scripts/base_train.py`) and `KVCache` decoding, `use_flex_doc_mask` is disabled automatically.
- In production `gpt2_loop_d1024`, training runs with `use_flex_doc_mask=False` and `window_pattern="L"` to enable `H100` `--fp8` and Flash Attention 3 throughput while preserving `bos_smear_fix=True`.

---

## 8. Mechanistic Diagnostics & Causal Interventions

1. **Per-Loop Logit Lens (`GPT.forward_diagnostics`)**:
   - Captures `h_pass1_end` (output of logical layer $s + L - 1$) and applies the shared Coda layers ($> s + RL - 1$), final RMSNorm, and `lm_head` to obtain Pass-1 logits $\ell^{(1)}$, comparing them against full Pass-2 logits $\ell^{(2)}$ on identical target bytes:
     - `bpb_pass1`, `bpb_pass2`, and refinement $\Delta\text{bpb} = \text{bpb}_{\text{pass2}} - \text{bpb}_{\text{pass1}}$
     - `wrong_to_right` vs `right_to_wrong` top-1 flips (`W→R − R→W` net accuracy gain and repair ratio)
     - `top1_flip_rate`, `mean_delta_p`, $\text{KL}(p_2 \| p_1)$, hidden-state cosine similarity $\cos(h_1, h_2)$, relative drift $\|h_2 - h_1\|_2 / \|h_1\|_2$, and mean `read_weights_mean`.
2. **Causal Read Interventions (`GPT.forward_eval`)**:
   - Evaluates the exact trained checkpoint under four Read modes without retraining:
     - `normal`: learned token-dependent convex Read weights
     - `shuffle`: permutes $w \in \mathbb{R}^{B \times T \times 3}$ across `(B, T)` (preserves exact marginal tap weights while breaking token-content routing)
     - `static`: drops `read_q` so weights collapse to softmax of learned `read_bias`
     - `off`: bypasses Read and passes raw `h_last` directly into Pass 2
   - Supports arbitrary inference loop depth via `loop_reps_override`.

---

## 9. Parameter Breakdown & Optimizer Scaling

### Production Model `gpt2_loop_d1024` vs Dense `20L` (`d=1024, V=32768, seq=2048`)

| Component | `gpt2_loop_d1024` (`12 → 20L`, `Read_XSA`) | Dense `20L` (`d=1024`, unshared) | Reduction |
|---|---:|---:|---|
| Token Embedding (`wte`) | `33,554,432` | `33,554,432` | `0%` |
| Unembedding (`lm_head`, untied) | `33,554,432` | `33,554,432` | `0%` |
| Value Embeddings (`value_embeds`) | `201,326,592` (`6` VE layers) | `335,544,320` (`10` VE layers) | `-40.0%` |
| Transformer Matrices (`transformer.h`) | `150,995,520` (`12` phys blocks) | `251,659,200` (`20` phys blocks) | `-40.0%` |
| Per-layer & Smear/Backout Scalars | `66` | `66` | `0%` |
| Loop Routing (`read_q` + `read_bias`) | `1,027` | `0` | `+1,027` |
| **Scaling Params** (`matrices + lm_head`) | **`184,549,952`** | **`285,213,632`** | **`-35.3%`** |
| **Total Parameters** | **`419,432,069` (`419.43M`)** | **`654,312,450` (`654.31M`)** | **`-35.9%`** |

- Active compute (`estimate_flops()`): `~2.2146 × 10^9` FLOPs/token (`2.21B` FLOPs/tok at `seq=2048`).
- Research scales (`2 + 4×2 + 2`, `V = 8192`):
  - `d=384`: `33,030,330` (`D8`), `33,030,338` (`L2`), `33,030,725` (`Read_XSA`, `+387` over `L2`), `46,399,754` (`D12`).
  - `d=512`: `50,331,882` (`D8`), `50,331,890` (`L2`), `50,332,405` (`Read_XSA`, `+515` over `L2`), `71,303,506` (`D12`).

### Hybrid `MuonAdamW` Optimizer & Horizon Weight-Decay Fix

- **Matrix weights** (`transformer.h`, deduplicated by `dict.fromkeys` so weight-tied loop blocks are updated once per step) use fused **Muon** (Nesterov momentum $\to$ `MuonEq` row balancing $\to$ 5-step `Polar Express` orthogonalization $\to$ `Muon+` norm renormalization $\to$ `NorMuon` variance reduction $\to$ cautious weight decay).
- **Embeddings, `lm_head`, `value_embeds`, scalars, and Read parameters** use fused **AdamW** with `dmodel_lr_scale = (n_embd / 768) ** -0.5` (`read_q`: `scalar_lr * 0.05 * dmodel_lr_scale`, `wd=0.01`; `read_bias`: `scalar_lr * 0.1 * dmodel_lr_scale`, `wd=0.0`).
- **Actual-horizon weight-decay scaling (`compute_scaled_weight_decay` in `scripts/base_train.py`)**: Scales Muon weight decay against the actual `--target-tokens` horizon $T_{\text{tot}}$ rather than `12 * scaling_params`:
  $$\text{wd}_{\text{scaled}} = \text{wd}_{\text{base}} \sqrt{\frac{B_{\text{tot}}}{B_{\text{ref}}}} \cdot \frac{D_{\text{ref}}}{T_{\text{tot}}}, \quad B_{\text{ref}} = 2^{19},\; D_{\text{ref}} = 1{,}321{,}210{,}944.$$
  For `gpt2_loop_d1024` at `12B` tokens (`wd_base = 0.28`), this prevents over-regularization by scaling Muon weight decay cleanly to `0.030829`.

---

## 10. Experimental Arms Summary (`nanochat/loop_configs.py`)

| Arm / Preset | Topology | Key Mechanisms | Status |
|---|---|---|---|
| `D8` / `D8more` | `8L` unlooped | Baseline 8L (`D8more`: FLOP-matched tokens via `D12/D8` FLOP ratio) | Reference baseline |
| `D12` | `12L` unlooped | Full-depth 12L anchor (`+40.5%` / `+41.7%` params vs `D8`) | Upper-bound anchor |
| `L2` | `2 + 4×2 + 2` | Weight-tied loop + `ve_mode="shared"` + `bos_smear_fix=True` | Loop baseline |
| `VE_ctrl` | `2 + 4×2 + 2` | `L2` with `ve_mode="none_pass2"` (Pass-2 VE ablated) | Proved Pass-2 VE critical |
| `Read_v1` / `Static` | `2 + 4×2 + 2` | Pure-convex norm-matched Read (`convex` vs `static` bias-only) | Read kept (`convex`) |
| `L2_XSA` | `2 + 4×2 + 2` | `L2` + zero-copy XSA on logical layers `8,9,10,11` | Zero-param win (`50%` rec) |
| `L2_NormLoRA` | `2 + 4×2 + 2` | `loop_norm_gains=True` + `loop_lora_rank=16` | Regressed; `loop_norm_gains` dropped |
| `DelayedRec` / `Read_XSA_Delay` | `2 + 4×2 + 2` | Pass 1 only for 50% steps, then `pass2_alpha` ramp | Dropped (starved Pass 2) |
| `Read_XSA_LoRA_v2` | `2 + 4×2 + 2` | `Read_XSA` + fixed fan-in/`r^-0.5`/LR Pass-2 MLP LoRA (`r=16`) | Bug fix proven; beaten by `Read_XSA` |
| **`Read_XSA`** | **`2 + 4×2 + 2`** | **`ve_mode="shared"` + `read_mode="convex"` + `xsa_layers="8,9,10,11"`** | **Phase 1–3 Champion** |
| **`gpt2_loop_d1024`** | **`2 + 8×2 + 2`** | **Production `Read_XSA` (`d=1024`, `xsa_layers="16,17,18,19"`)** | **12B Production Model** |
