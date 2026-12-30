# NanoLoop Experiments — Controlled Ablations (Phases 0–3) & Production Scaling (`gpt2_loop_d1024`)

This document presents the full experimental record for NanoLoop:
- **Part I (Phases 0–3)**: 27 controlled single-GPU runs on `NVIDIA A100-SXM4-40GB` using ClimbMix-400B (`V = 8192` RustBPE, `FlexAttention` document isolation), spanning mechanism screening (`d = 384, seq = 512`) through 3-seed scaling confirmation (`d = 512, seq = 2048`).
- **Part II (Production `gpt2_loop_d1024`)**: Full-scale **`gpt2_loop_d1024`** (`12 → 20` logical layers, `d = 1024`, `V = 32768`, `419.43M` parameters) pretrained for `12B` tokens on ClimbMix-400B and fine-tuned via Chat SFT.

All raw sanitized metrics backing this report live in [`results/summary_metrics.json`](../results/summary_metrics.json), [`results/gpt2_loop_d1024_metrics_history.jsonl`](../results/gpt2_loop_d1024_metrics_history.jsonl), [`results/gpt2_loop_d1024_base_meta.json`](../results/gpt2_loop_d1024_base_meta.json), and [`results/gpt2_loop_d1024_sft_meta.json`](../results/gpt2_loop_d1024_sft_meta.json). See [`ARCHITECTURE.md`](ARCHITECTURE.md) for exact model equations.

---

## Part I — Controlled Architecture & Scaling Ablations (Phases 0–3, 27 Runs)

### 1. Shared Experimental Protocol

| Setting | Phases 0 / 1A / 2A / 2B (`d = 384`) | Phase 3 (`d = 512`) |
|---|---|---|
| Hardware | Single `NVIDIA A100-SXM4-40GB` | Single `NVIDIA A100-SXM4-40GB` |
| Dataset & Tokenizer | ClimbMix-400B, RustBPE `V = 8192`, `uint16` streams, `1,048,576` tok `val.bin` & `heldout.bin` | Same tokenizer; `train.bin` sized to `890.2M` tok (`ep = 1` for `D8more`) |
| Architecture Controls | `d = 384`, `n_head = n_kv_head = 3` (`head_dim = 128`), `window = "L"`, `backout = "off"`, `bos_smear_fix = True` | `d = 512`, `n_head = n_kv_head = 4` (`head_dim = 128`), same controls |
| Looped Topology | `2 + 4×2 + 2` (`8` physical $\to$ `12` logical blocks, `28.8%` fewer params than `D12`) | `2 + 4×2 + 2` (`8` physical $\to$ `12` logical blocks, `29.4%` fewer params than `D12`) |
| Token Budget & Sequence | `500.0M` nominal (`15,259` steps @ `B_tot = 32,768`, `seq = 512`); `D8more = 711.6M` (`1.4231×`) | `600.0M` nominal (`18,311` steps @ `B_tot = 32,768`, `seq = 512:0.3, 1024:0.4, 2048:0.3`); `D8more = 872.7M` (`1.4545×`) |
| Optimizer & Schedule | `MuonAdamW` (`warmup = 40`, `warmdown = 0.65`, `final_lr_frac = 0.05`, `wd = 0.10`), `device_batch_tokens = 32,768` | Same (`B = 64 → 32 → 16`, `grad_accum = 1`) |
| Document Masking | `use_flex_doc_mask = True` (auto-selected by Phase 0) | `use_flex_doc_mask = True`; final eval at `seq = 2048` (both doc-isolated and flat) |

**Recovery % definition**: For any metric $B$, recovery of the depth gap $(D_8 \to D_{12})$ is defined as:
$$\text{Recovery \%} = \frac{B_{D8} - B_{\text{arm}}}{B_{D8} - B_{D12}} \times 100\%.$$

---

### 2. Phase 0 — A100 Calibration (`32` steps/arm, `d = 384, seq = 512, V = 8192`)

Executed via `scripts.loop_calibrate` with `use_flex_doc_mask` OFF vs ON:

| Arm | Steady tok/s (Flex ON) | Steady tok/s (Flex OFF) | Flex Overhead | Peak VRAM | Step-32 Notes |
|---|---:|---:|---:|---:|---|
| `D8` | `636.8k` | `780.3k` | `+18.39%` | `6.48 GiB` | `val_bpb = 2.2230–2.2243` |
| `D12` | `480.0k` | `561.7k` | `+14.54%` | `8.37 GiB` | 12-layer independent-weight anchor |
| `L2` | `488.5k` | `575.2k` | `+15.07%` | `10.62 GiB` | `+1.8%` faster steady tok/s than `D12` |
| `Read_v1` | `480.2k` | `565.7k` | `+15.11%` | `10.69 GiB` | `val_bpb = 2.1826` (early lead over anchors) |

- **Gate decision**: Mean FlexAttention overhead was **`15.78%`** ($\le 20\%$ threshold) $\implies$ `recommended_use_flex_doc_mask = True`.
- **Compute & runtime ratios**: `d12_d8_flops_ratio = 1.4231` (`174,589,344 / 122,684,400` FLOPs/tok), `d12_d8_wallclock_ratio = 1.2821`. Calibration forecasted `1.93 h` for 6-arm Phase 1A vs actual `7,124.5 s` (`1.98 h`, `2.6%` error).

---

### 3. Phase 1A — 6-Arm Baseline & Mechanism Screening (`d = 384, seq = 512, seed = 42`)

**Anchor gaps (`D8 → D12`)**: $\Delta\text{val\_bpb} = -0.024909$ (`1.104492 → 1.079583`), $\Delta\text{heldout\_bpb} = -0.024377$ (`1.072013 → 1.047636`).

| Arm | Params ($\Delta$ vs `D8`) | Tokens | Total FLOPs | `val_bpb` (Doc-Iso) | `val_flat` ($\Delta$) | `heldout_bpb` (Doc-Iso) | `heldout_flat` ($\Delta$) | Recovery (`val` / `held`) | `wall_s` (`train_s`) | `steady_tps` / MFU / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D8`** | `33,030,330` (`+0`) | `500.0M` | `6.134e16` | `1.104492` | — | `1.072013` | — | `0.00%` / `0.00%` | `935.7s` (—) | `632.0k` / — / *`6.48 GiB`*\* |
| **`D12`** | `46,399,754` (`+13.37M`) | `500.0M` | `8.730e16` | **`1.079583`** | — | **`1.047636`** | — | `100.0%` / `100.0%` | `1228.0s` (—) | `475.9k` / — / *`8.37 GiB`*\* |
| **`L2`** | `33,030,338` (`+8`) | `500.0M` | `8.730e16` | `1.093837` | — | `1.061189` | — | `42.78%` / `44.40%` | `1191.6s` (—) | *`488.5k`*\* / — / *`10.62 GiB`*\* |
| **`Read_v1`** | `33,030,725` (`+395`) | `500.0M` | `8.730e16` | `1.093001` | — | `1.060143` | — | `46.13%` / `48.69%` | `1221.3s` (—) | *`480.2k`*\* / — / *`10.69 GiB`*\* |
| **`VE_ctrl`** | `33,030,338` (`+8`) | `500.0M` | `8.729e16` | `1.096096` | `1.107074` (`+0.01098`) | `1.063380` | `1.074706` (`+0.01133`) | `33.71%` / `35.41%` | `1230.3s` (`1074.8s`) | `488.0k` / `27.31%` / `10,615.5 MiB` |
| **`D8more`** | `33,030,330` (`+0`) | `711.6M` | `8.730e16` | `1.090540` | `1.101483` (`+0.01094`) | `1.057770` | `1.068904` (`+0.01113`) | `56.01%` / `58.43%` | `1317.6s` (`1124.8s`) | `636.9k` / `25.05%` / `6,483.8 MiB` |

> \* Italicized VRAM / `steady_tps` entries reference identical-shape Phase 0 measurements (`VE_ctrl` and `D8more` confirm exact stability).

#### Phase 1A Per-Loop Logit Lens & Causal Read Results
- **Shared Pass-2 Value Embeddings (`L2` vs `VE_ctrl`)**: Removing Pass-2 VE degrades `val_bpb` by **`+0.002259`** (`-9.07 pp` recovery) and `heldout_bpb` by **`+0.002191`** (`-8.99 pp`) while saving zero wall-clock (`1230.3s` vs `1191.6s`). Logit Lens shows Pass-2 VE **doubles** Pass-2 refinement: `Δbpb` improves from `-0.0946` (`VE_ctrl`) to `-0.1943` (`L2`, `2.05×`), `kl_p2_p1` doubles from `0.2637` to `0.5270` (`2.00×`), and net `W→R − R→W` accuracy gain rises from `+3.52%` to `+8.17%` (`2.32×`). Pure backbone recurrence explains `78.8%` of `L2`'s gain over `D8`, while shared Pass-2 VE supplies the remaining `21.2%`.
- **Content-Dependent Read (`Read_v1`)**: Adding `+387` params (`+2.5%` wall-clock vs `L2`) improves `val_bpb` by `-0.000836` (`46.13%` recovery) and `heldout_bpb` by `-0.001046` (`48.69%` recovery), reaching `bpb_p1 -> p2: 1.3196 -> 1.0952` (`Δbpb = -0.2244`, `W→R = 12.68%`, `R→W = 3.15%`, net `+9.53%`, `kl = 0.6043`) with learned tap weights `[0.2734, 0.0892, 0.6374]`. Causal interventions on `val` are strictly monotonic: `normal 1.0930 < shuffle 1.1009 (+0.0079) < static 1.1082 (+0.0151) < off 1.1233 (+0.0303)`.
- **Honest Iso-Data vs Iso-FLOP vs Iso-Wall-Clock vs `D8more`**: At `d = 384`, `Read_v1` wins on iso-data (`500M` tok) and parameter efficiency (`-28.8%` vs `D12`), while `D8more` (`711.6M` tok, `ep = 1`) wins iso-FLOP (`1.090540` vs `1.093001`). Although `D8more` runs `+96.3s` slower than `Read_v1` (`1317.6s` vs `1221.3s`) and reads `1.096580` at step `20,500` (`train_s = 1062.6s`), its LR multiplier is still `0.1318` (`2.64×` the finished `0.0500`) and drops `-0.006040 BPB` over the last `5.6%` of linear warmdown — so an iso-wall-clock claim from un-decayed checkpoints would be invalid.

---

### 4. Phase 2A — v2 Mechanism Ablations (`d = 384, seq = 512, seed = 42`, `4,946.1s` / `1.37 h`)

| Arm | Params ($\Delta$ vs `L2`) | Total FLOPs | `val_bpb` ($\Delta$ vs `L2`) | `val_flat` ($\Delta$) | `heldout_bpb` ($\Delta$ vs `L2`) | `heldout_flat` ($\Delta$) | Recovery (`val` / `held`) | `wall_s` (`train_s`) | Logit Lens (`Δbpb` / net `W→R` / `mean_Δp` / `kl` / `cos_h`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`L2_XSA`** | `33,030,338` (`+0`) | `8.730e16` | **`1.092032`** (`-0.001805`) | **`1.101653`** (`+0.00962`) | **`1.059653`** (`-0.001536`) | **`1.069696`** (`+0.01004`) | **`50.02%`** / **`50.70%`** | `1258.1s` (`1090.7s`) | `-0.2358` / `+10.24%` (`4.16×`) / `0.1376` / `0.6420` / `0.8638` | **Major Win** |
| **`L2_NormLoRA`** | `33,088,706` (`+58,368`) | `8.730e16` | `1.100545` (`+0.006708`) | `1.111597` (`+0.01105`) | `1.067484` (`+0.006295`) | `1.079047` (`+0.01156`) | `15.85%` / `18.58%` | `1305.3s` (`1131.8s`) | `-0.2976` / `+11.31%` / `0.0513` / `0.8164` / `0.8438` | **Regressed** (3 bugs) |
| **`DelayedRec`** | `33,030,339` (`+1`) | `7.432e16` | `1.101458` (`+0.007621`) | `1.112292` (`+0.01083`) | `1.068164` (`+0.006975`) | `1.079437` (`+0.01127`) | `12.18%` / `15.79%` | `1137.6s` (`986.5s`) | `-0.0541` / `+1.72%` / `-0.0056` / `0.1565` / `0.9560` (`α=0.7020`) | **Dropped** |
| **`Best_Combo` (v1)** | `33,100,998` (`+70,660`) | `7.441e16` | `1.101533` (`+0.007696`) | `1.111342` (`+0.00981`) | `1.068641` (`+0.007452`) | `1.078869` (`+0.01023`) | `11.88%` / `13.83%` | `1245.1s` (`1076.1s`) | `-0.0199` / `+0.72%` / — / `0.0564` / `0.9778` (`α=0.2026`) | **Retired** |

#### Phase 2A Root-Cause Findings
1. **`L2_XSA` delivers `+0`-param breakthrough**: Recovers `50.02% / 50.70%` (`-0.001805 val` vs `L2`), runs `59.5s` faster than `D8more`, matches `D8more` on `val_flat` (`1.101653` vs `1.101483`), and trims cross-doc bleed (`+0.00962` vs `~0.0110`).
2. **Three bugs behind `L2_NormLoRA` regression**:
   - Transposed `kaiming_uniform_` on `(384, 16)` matrices (`loop_lora_a`, `read_w_a`) used `fan_in = 16` instead of `384` (`4.90×` amplitude / `24×` variance inflation).
   - Missing `rank ** -0.5` residual scaling paired with `10×` oversized `lora_lr` (`0.007071`).
   - Unconstrained `loop_norm_gains` across all 12 layers (`lr = 0.008839`, `wd = 0.0`), destabilizing parameter-free RMSNorm + $\text{ReLU}^2$ + Muon `wd = 0.10` + `ve_gate`.
   - All three low-rank bugs were patched (`Uniform(±1/sqrt(n_embd))`, `rank ** -0.5`, `10×` lower LRs), while `loop_norm_gains` was permanently dropped.
3. **`delayed_loop` retired**: `DelayedRec` saved only `-4.5%` wall-clock (`1137.6s` vs `1191.6s`) while losing `71.5%` of `L2`'s BPB gain because 8-layer Phase 1 locks shared weights into single-pass representations before Pass 2 begins under LR warmdown.

---

### 5. Phase 2B — Clean Combination Ablations (`d = 384, seq = 512, seed = 42`, `2,575.8s` / `0.72 h`)

| Arm | Params ($\Delta$ vs `L2`) | `val_bpb` ($\Delta$ vs `L2`) | `val_flat` ($\Delta$ vs `D8more`) | `heldout_bpb` ($\Delta$ vs `L2`) | `heldout_flat` ($\Delta$ vs `D8more`) | Recovery (`val` / `held`) | `wall_s` (`train_s`) | Interventions (`static` / `shuffle` / `off` $\Delta$) | Logit Lens (`Δbpb` / net `W→R` / `mean_Δp` / `kl`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`Read_XSA`** | `33,030,725` (`+387`) | **`1.090920`** (`-0.002917`) | **`1.100090`** (**`-0.001393`**) | **`1.058699`** (`-0.002490`) | **`1.068381`** (**`-0.000523`**) | **`54.49%`** / **`54.62%`** | **`1272.8s`** (`1110.6s`) | `+0.00827` / **`+0.02165`** / `+0.02291` (`rw=[0.2411, 0.0998, 0.6591]`) | `-0.2244` / `+9.83%` (`4.02×`) / `0.1266` / `0.6089` |
| **`Read_XSA_LoRA_v2`** | `33,079,877` (`+49,539`) | `1.091220` (`-0.002617`) | `1.100520` (`-0.000963`) | `1.059066` (`-0.002123`) | `1.068714` (`-0.000190`) | `53.28%` / `53.11%` | `1303.0s` (`1130.1s`) | `+0.00794` / `+0.01542` / `+0.02104` (`rw=[0.2437, 0.0988, 0.6575]`) | `-0.2341` / `+10.15%` (`4.11×`) / `0.1358` / `0.6326` |

- **`110.5%` superadditive synergy**: `Read_XSA` achieves `-0.002917 val_bpb` over `L2` vs additive expectation `-0.002641` (`Read_v1` `-0.000836` + `L2_XSA` `-0.001805`), while `shuffle` sensitivity jumps `2.74×` (`+0.02165` vs `+0.0079`).
- **Beats `D8more` (`711.6M` tok) on both flat splits**: `-0.001393 val_flat` and `-0.000523 heldout_flat`, running `44.8s` faster (`1272.8s` vs `1317.6s`) with `29.7%` fewer tokens.
- **Bug fix validated & parsimony wins**: Fixing the three low-rank bugs recovered `-0.009325 val_bpb` (`1.100545 → 1.091220`) and restored `mean_delta_p` (`0.0513 → 0.1358`). Yet lean **`Read_XSA`** (`+387` params) strictly beat `Read_XSA_LoRA_v2` (`+49,539` params) across all four BPB splits and wall-clock speed (`-30.2s`), earning sole promotion to Phase 3.

---

### 6. Phase 3 — 3-Seed Scaling Confirmation (`15/15` Runs, `d = 512, 600M` Tokens, `seq = 512 → 1024 → 2048`)

All 15 runs (`5 arms × 3 seeds [42, 137, 3407]`) completed in `30,826.9s` (`8.56 h`, peak VRAM `<= 10,881.7 MiB`, `40.7–45.0%` MFU).

#### 6.1 3-Seed Aggregated Summary (`mean ± std`, `ddof = 1`, `n = 3`)

**Anchor gaps (`D8 → D12`)**: $\Delta\text{val} = -0.024462$, $\Delta\text{heldout} = -0.023286$, $\Delta\text{val\_flat} = -0.022992$, $\Delta\text{heldout\_flat} = -0.021787$.

| Arm | Params | Tokens | `val_bpb` | `val` Rec% | `heldout_bpb` | `held` Rec% | `val_flat` | `v_flat` Rec% | `heldout_flat` | `h_flat` Rec% | Cross-Doc Bleed (`val` / `held`) | `wall_s` (`train_s`) | `steady_tps` / MFU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D8`** | `50,331,882` | `600.0M` | `1.021496 ± 0.000901` | `0.00%` | `0.986886 ± 0.000475` | `0.00%` | `1.045440 ± 0.000991` | `0.00%` | `1.011486 ± 0.000955` | `0.00%` | `+0.02394 ± 0.00117` / `+0.02460 ± 0.00123` | `1583.3 ± 55.0s` (`1352.8s`) | `462.2k` / `41.01%` |
| **`D12`** | `71,303,506` | `600.0M` | **`0.997034 ± 0.000507`** | `100.0%` | **`0.963600 ± 0.000441`** | `100.0%` | **`1.022448 ± 0.001720`** | `100.0%` | **`0.989699 ± 0.001785`** | `100.0%` | `+0.02541 ± 0.00121` / `+0.02610 ± 0.00136` | `2267.3 ± 83.5s` (`1844.4s`) | `337.6k` / `43.58%` |
| **`L2`** | `50,331,890` | `600.0M` | `1.010001 ± 0.000083` | `46.99%` | `0.975810 ± 0.000163` | `47.56%` | `1.034161 ± 0.000718` | `49.06%` | `1.000554 ± 0.000622` | `50.18%` | `+0.02416 ± 0.00074` / `+0.02474 ± 0.00078` | **`2045.2 ± 67.2s`** (`1788.5s`) | `347.6k` / `44.86%` |
| **`Read_XSA`** | `50,332,405` (`+515`) | `600.0M` | **`1.006222 ± 0.000442`** | **`62.44%`** | **`0.972033 ± 0.000750`** | **`63.78%`** | **`1.023843 ± 0.000690`** | **`93.93%`** | **`0.990483 ± 0.000684`** | **`96.40%`** | **`+0.01762 ± 0.00040`** / **`+0.01845 ± 0.00024`** | **`2123.4 ± 79.7s`** (`1843.0s`) | `337.9k` / `43.60%` |
| **`D8more`** | `50,331,882` | `872.7M` | `1.005904 ± 0.000427` | `63.74%` | `0.971980 ± 0.000692` | `64.01%` | `1.031054 ± 0.001007` | `62.57%` | `0.997827 ± 0.001135` | `62.69%` | `+0.02515 ± 0.00100` / `+0.02585 ± 0.00118` | `2256.4 ± 13.9s` (`1919.8s`) | `459.7k` / `40.79%` |

#### 6.2 Paired 3-Seed Differences (`Read_XSA − Reference`, `mean ± std`, `ddof = 1`)

| Comparison | $\Delta\text{val\_bpb}$ | $\Delta\text{heldout\_bpb}$ | $\Delta\text{val\_flat}$ | $\Delta\text{heldout\_flat}$ | $\Delta\text{wall\_s}$ | Seed Win Rate (`Read_XSA`) |
|---|---:|---:|---:|---:|---:|---|
| **`Read_XSA − L2`** | **`-0.003779 ± 0.000362`** | **`-0.003777 ± 0.000742`** | **`-0.010318 ± 0.001246`** | **`-0.010071 ± 0.000970`** | `+78.1 ± 14.2s` | **3/3 seeds across all 4 BPB metrics** |
| **`Read_XSA − D8more`** | `+0.000318 ± 0.000709` | **`+0.000053 ± 0.001211`** | **`-0.007211 ± 0.001654`** | **`-0.007344 ± 0.001814`** | **`-133.1 ± 89.6s`** | **3/3 flat**, 1/3 doc-iso (`seed=137` wins all 4), `31.3%` fewer tokens |
| **`Read_XSA − D12`** | `+0.009188 ± 0.000425` | `+0.008433 ± 0.000636` | `+0.001395 ± 0.001100` | **`+0.000784 ± 0.001468`** | **`-143.9 ± 4.5s`** | Beats `D12` on `seed=137` `heldout_flat` (`-0.000726`), `29.41%` fewer params |

#### 6.3 Complete Per-Seed Phase 3 Runs (`15/15`)

| Arm | Seed | `val_bpb` | `heldout_bpb` | `val_flat` | `heldout_flat` | `wall_s` | `train_s` | `steady_tps` | MFU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D8` | `42` | `1.021386` | `0.986965` | `1.044307` | `1.010428` | `1646.8s` | `1423.5s` | `463,459` | `41.12%` |
| `D8` | `137` | `1.022447` | `0.987316` | `1.046144` | `1.011744` | `1549.3s` | `1315.3s` | `462,284` | `41.02%` |
| `D8` | `3407` | `1.020656` | `0.986376` | `1.045870` | `1.012286` | `1553.8s` | `1319.6s` | `460,901` | `40.89%` |
| `D12` | `42` | `0.997252` | `0.963867` | `1.023155` | `0.990357` | `2363.6s` | `1934.1s` | `337,886` | `43.61%` |
| `D12` | `137` | `0.997395` | `0.963841` | `1.023702` | `0.991062` | `2215.4s` | `1794.4s` | `338,447` | `43.68%` |
| `D12` | `3407` | `0.996455` | `0.963091` | `1.020487` | `0.987678` | `2222.9s` | `1804.8s` | `336,595` | `43.44%` |
| `L2` | `42` | `1.010084` | `0.975838` | `1.034366` | `1.000722` | `2121.8s` | `1865.0s` | `348,432` | `44.97%` |
| `L2` | `137` | `1.010001` | `0.975957` | `1.033362` | `0.999865` | `1995.8s` | `1745.0s` | `348,147` | `44.93%` |
| `L2` | `3407` | `1.009919` | `0.975635` | `1.034754` | `1.001075` | `2018.1s` | `1755.6s` | `346,161` | `44.67%` |
| `Read_XSA` | `42` | `1.006714` | `0.972899` | `1.024369` | `0.991228` | `2215.1s` | `1931.8s` | `337,924` | `43.61%` |
| `Read_XSA` | `137` | **`1.006094`** | **`0.971607`** | `1.024098` | **`0.990336`** | `2071.7s` | `1796.5s` | `338,197` | `43.65%` |
| `Read_XSA` | `3407` | `1.005859` | `0.971593` | `1.023061` | `0.989884` | `2083.3s` | `1800.8s` | `337,460` | `43.55%` |
| `D8more` | `42` | `1.005623` | `0.971647` | `1.029977` | `0.996539` | `2244.8s` | `1914.7s` | `460,836` | `40.89%` |
| `D8more` | `137` | `1.006396` | `0.972776` | `1.031212` | `0.998258` | `2252.7s` | `1919.6s` | `459,831` | `40.80%` |
| `D8more` | `3407` | `1.005694` | `0.971518` | `1.031973` | `0.998683` | `2271.8s` | `1925.2s` | `458,555` | `40.69%` |

#### 6.4 3-Seed Mechanistic Diagnostics & Monotonic Read Interventions (`d = 512, seq = 2048`)

| Arm (`seed`) | `bpb_p1 → p2` ($\Delta\text{bpb}$) | `top1_flip` | `W→R` / `R→W` (Net) | `mean_Δp` | `kl_p2_p1` | `cos_h` | Interventions (`shuffle` / `static` / `off` $\Delta$) & `read_weights_mean` |
|---|---:|---:|---:|---:|---:|---:|---|
| `L2` (`42`) | `1.2030 → 1.0138` (`-0.1892`) | `35.38%` | `11.47%` / `3.13%` (`+8.34%`) | `0.1227` | `0.5135` | `0.8453` | — |
| `L2` (`137`) | `1.2002 → 1.0136` (`-0.1866`) | — | `11.28%` / `3.16%` (`+8.12%`) | `0.1216` | `0.5100` | `0.8430` | — |
| `L2` (`3407`) | `1.1729 → 1.0135` (`-0.1594`) | — | `10.41%` / `3.12%` (`+7.29%`) | `0.1000` | `0.4352` | `0.8653` | — |
| **`L2` (`mean ± std`)** | **`-0.1784 ± 0.0165`** | — | **`11.05±0.57%` / `3.14±0.02%` (`+7.92±0.55%`)** | **`0.1148 ± 0.0128`** | **`0.4862 ± 0.0442`** | **`0.8512 ± 0.0123`** | — |
| `Read_XSA` (`42`) | `1.3922 → 1.0103` (`-0.3819`) | `47.38%` | `19.51%` / `3.20%` (`+16.31%`) | `0.1837` | `1.0441` | `0.8207` | `+0.01335` / `+0.05117` / `+0.08868`; `[0.3990, 1.70e-09, 0.6010]` |
| `Read_XSA` (`137`) | `1.3252 → 1.0097` (`-0.3155`) | `43.33%` | `16.56%` / `3.20%` (`+13.36%`) | `0.1753` | `0.8607` | `0.8232` | `+0.00917` / `+0.03499` / `+0.05755`; `[0.3719, 3.62e-10, 0.6281]` |
| `Read_XSA` (`3407`) | `1.3167 → 1.0096` (`-0.3071`) | `42.76%` | `16.53%` / `3.11%` (`+13.42%`) | `0.1599` | `0.8350` | `0.8243` | `+0.01036` / `+0.04897` / `+0.07678`; `[0.3962, 4.51e-10, 0.6038]` |
| **`Read_XSA` (`mean ± std`)** | **`-0.3348 ± 0.0410`** | **`44.49 ± 2.52%`** | **`17.53±1.71%` / `3.17±0.05%` (`+14.36±1.69%`, `5.53×`)** | **`0.1730 ± 0.0121`** | **`0.9133 ± 0.1140`** | **`0.8227 ± 0.0018`** | **`+0.01096±0.00215` / `+0.04504±0.00877` / `+0.07434±0.01571`**; **`[0.3890±0.0149, ~0, 0.6110±0.0149]`** |

#### 6.5 Positive Scaling Shift (`d = 384, seq = 512` $\to$ `d = 512, seq = 2048`)

| Scaling Metric | `d = 384, seq = 512, 500M` (1 seed) | `d = 512, seq = 2048, 600M` (**3-seed mean**) | Scaling Shift |
|---|---:|---:|---|
| `L2` doc-isolated recovery (`val` / `heldout`) | `42.78%` / `44.40%` | `46.99%` / `47.56%` | `+4.21 pp` / `+3.16 pp` |
| **`Read_XSA` doc-isolated recovery (`val` / `heldout`)** | `54.49%` / `54.62%` | **`62.44%` / `63.78%`** | **`+7.95 pp` / `+9.16 pp`** |
| `Read_XSA` gain over `L2` ($\Delta\text{val}$ / $\Delta\text{heldout}$) | `-0.002917` / `-0.002490` | **`-0.003779` / `-0.003777`** | **`+29.5%` / `+51.7%` larger** |
| **`Read_XSA` flat recovery of `D12` (`val` / `heldout`)** | — | **`93.93%` / `96.40%`** | **Near-complete `D12` parity** |
| **`Read_XSA` vs `D8more` flat win (`val` / `heldout`)** | `-0.001393` / `-0.000523` | **`-0.007211` / `-0.007344`** | **`5.2×` / `14.0×` larger win** |
| `Read_XSA` `off` intervention penalty | `+0.02291` | **`+0.07434 ± 0.01571`** | **`3.24×` stronger Read reliance** |
| `Read_XSA` `read_weights_mean` `[h_2, h_4, h_6]` | `[0.2411, 0.0998, 0.6591]` | **`[0.3890±0.0149, 8.4e-10, 0.6110±0.0149]`** | **3/3 seeds cleanly prune `h_4 → 0`** |

![Ablations and Phase 3 Scaling](../assets/figures/ablation_and_scaling.png)

![Mechanistic Diagnostics and Causal Read Interventions](../assets/figures/mechanistic_diagnostics.png)

---

## Part II — Production `gpt2_loop_d1024` (`12B` Base Pretraining + Chat SFT)

### 7. Production Configuration & Training Setup

| Attribute | Value |
|---|---|
| Preset & Topology | `gpt2_loop_d1024` (`2 + 8×2 + 2`, `12` physical $\to$ `20` logical blocks) |
| Width & Heads | `d_model = 1024`, `n_head = n_kv_head = 8` (`head_dim = 128`) |
| Vocabulary & Context | `vocab_size = 32,768` (RustBPE), `sequence_len = 2,048`, `window_pattern = "L"` |
| Loop Mechanisms | `read_mode = "convex"` (`+1,027` params), `xsa_layers = "16,17,18,19"` (`+0`), `ve_mode = "shared"`, `backout_mode = "off"`, `bos_smear_fix = True` |
| Parameters & Compute | `419,432,069` total (`-35.90%` vs dense `20L` `654,312,450`), `2,214,598,416` FLOPs/tok |
| Hardware & Precision | Single `NVIDIA A100-SXM4-40GB` (`39.5 GiB`), `BF16` (`fp8 = False`), `use_flex_doc_mask = False` |
| Dataset & Batching | ClimbMix-400B (`280` train shards + `shard_06542` val), `device_batch_size = 8`, `total_batch_size = 524,288` tok |
| Base Optimizer | `MuonAdamW` (`embedding_lr = 0.3`, `unembedding_lr = 0.008`, `matrix_lr = 0.02`, `scalar_lr = 0.5`, base `wd = 0.28` $\to$ scaled `0.030829`, `warmup = 40`, `warmdown = 0.65`, `final_lr_frac = 0.05`) |
| Chat SFT Setup | `SmolTalk` (`train`) + `MMLU ×3` + `GSM8K ×4`, `device_batch_size = 8`, `init_lr_frac = 0.8`, `warmdown = 0.5`, `final_lr_frac = 0.0`, `load_optimizer = 1` |

### 8. Production Results Summary (Base + Chat SFT)

| Stage | Final Step | Tokens | Final `val_bpb` | `CORE` (22 tasks) | `ChatCORE` | MFU | Train / Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base Pretraining** | `22,888` | `11,999,903,744` (`12.00B`) | **`0.745026`** *(step `22,500`: `0.746192`)* | **`0.244235`** *(`95.2%` of GPT-2 124M `0.2565`)* | — | `56.28%` final *(mean `59.23%`, range `56.13–61.81%`)* | `40.02 h` (`144,069.10 s`) / `43.89 h` (`157,990.39 s`) |
| **Chat SFT** | `934` | `1` epoch mixture | **`0.299034`** *(`eval_tokens = 20,971,520`)* | — | `N/A` *(not persisted in `meta_000934.json`)* | — | — |

#### Base Pretraining Trajectory (`metrics_history.jsonl`, CORE Milestones)

| Step | Tokens Trained | `val_bpb` | `CORE` Score | MFU | Wall Time (`h`) |
|---:|---:|---:|---:|---:|---:|
| `0` | `0` | `3.171399` | — | — | `0.06 h` |
| `2,000` | `1.05B` | `0.868130` | `0.147622` | `61.25%` | `3.78 h` |
| `4,000` | `2.10B` | `0.841229` | `0.164426` | `61.34%` | `7.47 h` |
| `6,000` | `3.15B` | `0.829666` | `0.173464` | `61.24%` | `11.15 h` |
| `8,000` | `4.19B` | `0.821803` | `0.177264` | `61.79%` | `14.82 h` |
| `10,000` | `5.24B` | `0.807144` | `0.194624` | `61.81%` | `18.49 h` |
| `12,000` | `6.29B` | `0.795390` | `0.224090` | `61.75%` | `22.15 h` |
| `14,000` | `7.34B` | `0.784578` | `0.215553` | `56.13%` | `26.02 h` |
| `16,000` | `8.39B` | `0.774480` | `0.217336` | `56.21%` | `30.03 h` |
| `18,000` | `9.44B` | `0.764919` | `0.234718` | `56.24%` | `34.03 h` |
| `20,000` | `10.49B` | `0.756027` | `0.233673` | `56.20%` | `38.04 h` |
| `22,000` | `11.53B` | `0.747910` | `0.241142` | `56.21%` | `42.05 h` |
| **`22,888`** | **`12.00B`** | **`0.745026`** | **`0.244235`** | **`56.28%`** | **`43.89 h`** |

#### Final Step `22,888` Per-Task Centered CORE Breakdown (`22` Tasks, Mean = `0.244235`)

| Task | Centered Score | Task | Centered Score |
|---|---:|---|---:|
| `arc_easy` | `0.5893` | `winograd` | `0.2601` |
| `piqa` | `0.5040` | `copa` | `0.2600` |
| `bigbench_cs_algorithms` | `0.4440` | `arc_challenge` | `0.1920` |
| `bigbench_qa_wikidata` | `0.4320` | `openbook_qa` | `0.1840` |
| `lambada_openai` | `0.4260` | `bigbench_language_identification` | `0.1727` |
| `squad` | `0.4040` | `bigbench_operators` | `0.1714` |
| `hellaswag` | `0.3547` | `bigbench_dyck_languages` | `0.1180` |
| `hellaswag_zeroshot` | `0.3547` | `agi_eval_lsat_ar` | `0.1087` |
| `coqa` | `0.2760` | `commonsense_qa` | `0.1000` |
| `jeopardy` | `0.0660` | `winogrande` | `0.0240` |
| `bigbench_repeat_copy_logic` | `0.0000` | `boolq` | `-0.0684` |

![Production gpt2_loop_d1024 Training Curves and CORE Trajectory](../assets/figures/prod_gpt2_loop_d1024_curves.png)

---

## Part III — Reproduction Commands

### 1. Environment & CPU Regression Tests
```bash
uv sync --extra cpu --group dev
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v \
  tests/test_loop_gpt.py tests/test_loop_pipeline.py \
  tests/test_gpt2_loop_prod.py tests/test_download_weights.py
```

### 2. Regenerate Publication Figures (`300` DPI PNGs)
```bash
python scripts/plot_results.py --results-dir results --out-dir assets/figures
```

### 3. Controlled Ablations (Phases 0–3)
```bash
# 1) Prepare ClimbMix V=8192 uint16 binary splits (e.g. Phase 3 sizing)
python -m scripts.loop_prep \
  --data-dir ./nanochat_data_p3 \
  --tokenizer-dir ./nanochat_tokenizer \
  --vocab-size 8192 \
  --train-tokens 890181790 \
  --val-tokens 1048576 \
  --heldout-tokens 1048576 \
  --shards 20

# 2) Phase 0 calibration (FlexAttention OFF vs ON)
python -m scripts.loop_calibrate \
  --data-dir ./nanochat_data_p3 \
  --out-dir ./nanochat_calibration \
  --d-model 384 --seq-len 512 --vocab-size 8192 \
  --phase1-tokens 500000000

# 3) Phase 3 3-seed confirmation (d=512, 600M tokens, progressive 512->1024->2048)
for SEED in 42 137 3407; do
  for ARM in D8 D12 L2 Read_XSA D8more; do
    python -m scripts.loop_train \
      --arm "$ARM" --seed "$SEED" \
      --data-dir ./nanochat_data_p3 \
      --out-dir ./runs/phase3 \
      --d-model 512 --seq-len 2048 --seq-schedule "512:0.3,1024:0.4,2048:0.3" \
      --vocab-size 8192 --tokens 600000000 \
      --total-batch-size 32768 --device-batch-tokens 32768 \
      --use-flex-doc-mask --eval-every 250 --save-every 250 --keep-checkpoints 2 \
      --delete-opt-on-finish
  done
done
```
For interactive Colab execution, use [`notebooks/nanochat_loop_A100_v2.ipynb`](../notebooks/nanochat_loop_A100_v2.ipynb).

### 4. Production `gpt2_loop_d1024` (`12B` Base + Chat SFT)
```bash
# 1) Download ClimbMix shards and train V=32768 tokenizer
python -m nanochat.dataset -n 280 -w 8
python -m scripts.tok_train

# 2) Pretrain gpt2_loop_d1024 for 12B tokens (A100-40GB BF16: --device-batch-size 8; H100 FP8: add --fp8 --device-batch-size 16)
python -m scripts.base_train \
  --loop-preset gpt2_loop_d1024 \
  --window-pattern L \
  --target-tokens 12000000000 \
  --total-batch-size 524288 \
  --device-batch-size 8 \
  --eval-every 500 \
  --core-metric-every 2000 \
  --save-every 500 \
  --keep-checkpoints 2 \
  --auto-resume \
  --model-tag gpt2_loop_d1024

# 3) Supervised Fine-Tuning (Chat SFT)
python -m scripts.chat_sft \
  --model-tag gpt2_loop_d1024 \
  --device-batch-size 8 \
  --eval-every 200 \
  --chatcore-every 200

# 4) Evaluate Base CORE / ChatCORE or talk via CLI
python -m scripts.base_eval --model-tag gpt2_loop_d1024
python -m scripts.chat_eval -i sft -g gpt2_loop_d1024
python -m scripts.chat_cli -i sft -g gpt2_loop_d1024
```
For resumable Colab execution with Google Drive sync, use [`notebooks/gpt2_loop_prod.ipynb`](../notebooks/gpt2_loop_prod.ipynb).
