#!/usr/bin/env python3
"""
Generate all 4 publication-grade 300-DPI figures for NanoLoop (Read_XSA) from
sanitized benchmark outputs in `results/`.

Usage:
    python scripts/plot_results.py
    python scripts/plot_results.py --results-dir results --out-dir assets/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


# Publication-grade global styling & colorblind-safe Okabe-Ito-inspired palette
PALETTE = {
    "read_xsa": "#1D4ED8",     # Champion: deep cobalt blue
    "d12": "#0D9488",          # Dense 12L/20L anchor: slate teal
    "d8": "#64748B",           # Dense 8L anchor: cool slate
    "d8more": "#D97706",       # Iso-FLOP extra-tokens anchor: amber
    "l2": "#7C3AED",           # Vanilla loop baseline: violet
    "read_v1": "#0284C7",      # Convex Read alone: sky blue
    "l2_xsa": "#0891B2",       # XSA alone: cyan-teal
    "lora_v2": "#4F46E5",      # Fixed LoRA v2: indigo
    "regressed": "#DC2626",    # Ablated/regressed arms & GPT-2 baseline: crimson
    "muted": "#94A3B8",        # Muted gray
    "positive": "#059669",     # Positive repair / synergy: emerald
    "bg_card": "#F8FAFC",      # Subtle card fill
    "border": "#CBD5E1",       # Subtle border
    "text": "#0F172A",         # Dark slate text
    "subtext": "#475569",      # Secondary slate text
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "figure.titlesize": 14.0,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#334155",
    lw: float = 1.4,
    title_color: str = "#0F172A",
    sub_color: str = "#475569",
    title_size: float = 9.5,
    sub_size: float = 7.8,
    linestyle: str = "-",
    zorder: int = 3,
    radius: float = 1.1,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
    return box


def _draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.6,
    rad: float = 0.0,
    style: str = "-",
    mutation_scale: float = 12,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=style,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: Architecture Diagram (NanoLoop Read_XSA)
# ---------------------------------------------------------------------------
def plot_architecture(summary: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Header banner
    ax.text(
        50,
        59.3,
        "NanoLoop (Read_XSA) Architecture: 2 + L×2 + 2 Weight-Tied Recurrence",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color=PALETTE["text"],
    )
    ax.text(
        50,
        56.6,
        "Unified Topology: Phase 0–3 (L=4: 8→12L, 50.33M params, −29.4% vs D12)  &  Production gpt2_loop_d1024 (L=8: 12→20L, 419.43M params, −35.9% vs Dense 20L)",
        ha="center",
        va="center",
        fontsize=9.6,
        color=PALETTE["subtext"],
    )

    # Subtle main-flow backdrop
    flow_bg = FancyBboxPatch(
        (1.0, 23.0),
        98.0,
        31.2,
        boxstyle="round,pad=0.0,rounding_size=1.4",
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        linewidth=1.0,
        zorder=0,
    )
    ax.add_patch(flow_bg)

    y_mid = 39.0
    box_h = 9.0
    y_bot = y_mid - box_h / 2

    # 1. Input + Embed
    _draw_box(
        ax, 2.2, y_bot, 9.3, box_h,
        "Embed + Smear",
        "wte + BOSSmearFix\nx₀ residual anchor",
        facecolor="#EFF6FF", edgecolor="#3B82F6", title_size=9.2, sub_size=7.4,
    )
    _draw_arrow(ax, (11.5, y_mid), (13.6, y_mid), color="#334155")

    # 2. Prelude
    _draw_box(
        ax, 13.6, y_bot, 9.8, box_h,
        "Prelude (2 Blocks)",
        "Logical 0–1 (Phys 0–1)\nOdd phys Value Embed",
        facecolor="#F1F5F9", edgecolor="#475569", title_size=9.2, sub_size=7.4,
    )
    _draw_arrow(ax, (23.4, y_mid), (26.0, y_mid), color="#334155")

    # Tap marker h_pre
    ax.plot(24.7, y_mid, "o", color=PALETTE["read_xsa"], markersize=5.5, zorder=6)
    ax.text(24.7, y_mid - 2.3, "h_pre", ha="center", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["read_xsa"])

    # 3. Pass 1 (split visually into first half & second half for h_mid tap)
    _draw_box(
        ax, 26.0, y_bot, 15.8, box_h,
        "Shared Loop — Pass 1",
        "L blocks (Logical 2 .. 1+L)\nPhys 2..1+L  +  Shared VE",
        facecolor="#EDE9FE", edgecolor=PALETTE["l2"], lw=1.6, title_size=9.4, sub_size=7.6,
    )
    # Tap h_mid at center top of Pass 1
    ax.plot(33.9, y_bot + box_h, "o", color=PALETTE["muted"], markersize=5.0, zorder=6)
    ax.text(33.9, y_bot + box_h + 1.0, "h_mid", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["subtext"])

    _draw_arrow(ax, (41.8, y_mid), (47.2, y_mid), color=PALETTE["text"], lw=1.8)
    ax.plot(44.4, y_mid, "o", color=PALETTE["text"], markersize=5.5, zorder=6)
    ax.text(44.4, y_mid - 2.2, "h_p1", ha="center", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["text"])

    # 4. Convex Read Gate
    _draw_box(
        ax, 47.2, y_bot - 1.0, 12.2, box_h + 2.0,
        "Convex Read Gate",
        "Norm-matched 3-tap router\nw = [0.389, 0.000, 0.611]\n(+d+3 params at Pass-2 entry)",
        facecolor="#DBEAFE", edgecolor=PALETTE["read_xsa"], lw=2.0,
        title_color=PALETTE["read_xsa"], sub_color="#1E3A8A", title_size=9.5, sub_size=7.5,
    )
    _draw_arrow(ax, (59.4, y_mid), (62.2, y_mid), color=PALETTE["read_xsa"], lw=1.9)

    # Skip-connection arcs into Convex Read Gate
    _draw_arrow(ax, (24.7, y_mid + 0.5), (50.6, y_bot + box_h + 1.0), color=PALETTE["read_xsa"], lw=2.2, rad=-0.34, zorder=5)
    ax.text(
        37.6, 51.6,
        "Skip Highway  w₀ = 0.389 ± 0.015",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["read_xsa"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=PALETTE["read_xsa"], lw=0.9),
        zorder=7,
    )

    _draw_arrow(ax, (33.9, y_bot + box_h + 0.4), (53.2, y_bot + box_h + 1.0), color=PALETTE["muted"], lw=1.3, rad=-0.22, style="--", zorder=5)
    ax.text(
        45.2, 48.2,
        "w₁ ≈ 0 (pruned <2e-9)",
        ha="center", va="center", fontsize=7.6, color=PALETTE["subtext"],
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor=PALETTE["border"], lw=0.8),
        zorder=7,
    )

    ax.text(
        44.4, y_mid + 1.9,
        "w₂ = 0.611",
        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["text"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="none"),
        zorder=7,
    )

    # 5. Pass 2 (Same physical blocks + final 2 have XSA)
    _draw_box(
        ax, 62.2, y_bot, 16.6, box_h,
        "Shared Loop — Pass 2",
        "SAME L phys blocks (2..1+L)\nShared VE + XSA on last 2 layers",
        facecolor="#EDE9FE", edgecolor=PALETTE["l2"], lw=1.6, title_size=9.4, sub_size=7.5,
    )
    _draw_arrow(ax, (78.8, y_mid), (81.1, y_mid), color="#334155")

    # 6. Coda
    _draw_box(
        ax, 81.1, y_bot, 9.6, box_h,
        "Coda (2 Blocks)",
        "Last 2 logical layers\n+ XSA active",
        facecolor="#FEF3C7", edgecolor=PALETTE["d8more"], lw=1.6, title_size=9.1, sub_size=7.4,
    )
    _draw_arrow(ax, (90.7, y_mid), (92.6, y_mid), color="#334155")

    # 7. Output Head
    _draw_box(
        ax, 92.6, y_bot, 5.5, box_h,
        "Head",
        "RMSNorm\nlm_head\nsoftcap 15",
        facecolor="#ECFDF5", edgecolor=PALETTE["d12"], lw=1.4, title_size=9.0, sub_size=7.1,
    )

    # XSA bracket over final 4 logical layers (last half of Pass 2 + Coda)
    ax.plot([70.3, 70.3, 90.7, 90.7], [44.2, 45.6, 45.6, 44.2], color=PALETTE["d8more"], lw=1.8, zorder=5)
    ax.text(
        80.5, 47.4,
        "Zero-Param XSA on Final 4 Logical Layers\n({8,9,10,11} at L=4  |  {16,17,18,19} at L=8)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor=PALETTE["d8more"], lw=1.0),
        zorder=6,
    )

    # Weight-tying & shared VE bracket underneath Pass 1 <-> Pass 2
    ax.plot([33.9, 33.9, 70.5, 70.5], [33.8, 29.5, 29.5, 33.8], color=PALETTE["l2"], lw=1.6, linestyle="--", zorder=5)
    ax.text(
        52.55, 27.1,
        "Weight-Tied Physical Pool (2..1+L)  +  Shared Pass-2 Value Embeddings (ve_mode=\"shared\": 2.05× Pass-2 Δbpb leverage)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F3FF", edgecolor=PALETTE["l2"], lw=1.0),
        zorder=6,
    )

    # Bottom 3 Callout Cards
    card_y, card_h = 1.8, 19.2
    # Card 1: Convex Read Math
    _draw_box(
        ax, 1.5, card_y, 31.0, card_h, "",
        facecolor="#FFFFFF", edgecolor=PALETTE["read_xsa"], lw=1.4, radius=1.2,
    )
    ax.text(17.0, card_y + card_h - 2.3, "1. Convex Read Gate (+d+3 params)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["read_xsa"])
    card1_lines = (
        "• Taps: [h_pre, h_mid, h_p1] → K_j = RMSNorm(h_j)\n"
        "• Logits: s_j = b_j + (K_j · q) / √d,   b_init = [−6, −6, 0]\n"
        "• Output: y = RMS(h_p1) · Σ_j softmax(s)_j K_j\n"
        "• Phase 3 (3-seed): w = [0.389±0.015, ~0, 0.611±0.015]\n"
        "• Causal proof: normal < shuffle < static < off (+0.0743 BPB)"
    )
    ax.text(2.8, card_y + card_h - 5.0, card1_lines, ha="left", va="top", fontsize=8.1, color=PALETTE["text"], linespacing=1.48)

    # Card 2: XSA Math
    _draw_box(
        ax, 34.5, card_y, 31.0, card_h, "",
        facecolor="#FFFFFF", edgecolor=PALETTE["d8more"], lw=1.4, radius=1.2,
    )
    ax.text(50.0, card_y + card_h - 2.3, "2. Exclusive Self-Attention (+0 params)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#B45309")
    card2_lines = (
        "• Applied at final 4 logical layers (fp32, zero-copy GQA)\n"
        "• Unit value dir: v̂ = v / (‖v‖₂ + ε)\n"
        "• Orthogonal projection: y_⊥ = y − ⟨y, v̂⟩ v̂\n"
        "• Synergy: 110.5% superadditive with Read; amplifies\n"
        "  content-routing (2.74× shuffle penalty) & cuts bleed −30%"
    )
    ax.text(35.8, card_y + card_h - 5.0, card2_lines, ha="left", va="top", fontsize=8.1, color=PALETTE["text"], linespacing=1.48)

    # Card 3: Scale Blueprint
    p3_rx = summary["phase3_d512_seq2048_3seed"]["aggregated"]["Read_XSA"]
    p3_d12 = summary["phase3_d512_seq2048_3seed"]["aggregated"]["D12"]
    prod = summary["production_gpt2_loop_d1024"]
    _draw_box(
        ax, 67.5, card_y, 31.0, card_h, "",
        facecolor="#FFFFFF", edgecolor=PALETTE["d12"], lw=1.4, radius=1.2,
    )
    ax.text(83.0, card_y + card_h - 2.3, "3. Parameter & FLOP Blueprint", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["d12"])
    card3_lines = (
        f"• Phase 3 (L=4, d=512, V=8K, seq=2048): 8→12L\n"
        f"  {p3_rx['params']/1e6:.2f}M params (−29.4% vs D12 {p3_d12['params']/1e6:.2f}M), Read +515\n"
        f"• Prod gpt2_loop_d1024 (L=8, d=1024, V=32K): 12→20L\n"
        f"  {prod['parameters']['total']/1e6:.2f}M params (−35.9% vs 20L {prod['parameters']['dense_20l_equivalent_total']/1e6:.2f}M), Read +1,027\n"
        f"  {prod['parameters']['flops_per_token']/1e9:.3f}G FLOPs/tok · 12.0B tokens · backout=\"off\""
    )
    ax.text(68.8, card_y + card_h - 5.0, card3_lines, ha="left", va="top", fontsize=8.0, color=PALETTE["text"], linespacing=1.45)

    plt.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Production gpt2_loop_d1024 Curves
# ---------------------------------------------------------------------------
def plot_production_curves(summary: dict, history_rows: list[dict], out_path: Path) -> None:
    prod = summary["production_gpt2_loop_d1024"]
    base = prod["base_pretraining"]
    sft = prod["chat_sft"]

    tokens_b = np.array([r["tokens"] / 1e9 for r in history_rows])
    val_bpb = np.array([r["val_bpb"] for r in history_rows])

    core_rows = [r for r in history_rows if r.get("core_metric") is not None]
    core_tokens_b = np.array([r["tokens"] / 1e9 for r in core_rows])
    core_scores = np.array([r["core_metric"] for r in core_rows])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=300)
    fig.suptitle(
        "Production gpt2_loop_d1024 (12→20L Read_XSA, 419.4M Params) — 12B Token Pretraining & Chat SFT",
        y=0.98,
    )

    # Left panel: Validation BPB (steps 500..22888 + step 0 inset)
    mask_nonzero = tokens_b > 0
    ax0.plot(
        tokens_b[mask_nonzero],
        val_bpb[mask_nonzero],
        "-o",
        color=PALETTE["read_xsa"],
        linewidth=2.2,
        markersize=3.6,
        label="gpt2_loop_d1024 Val BPB (steps 500–22,888)",
        zorder=4,
    )
    warmdown_tok_b = (int(round(0.35 * base["final_step"])) * prod["hardware"]["total_batch_size_tokens"]) / 1e9
    ax0.axvline(warmdown_tok_b, color=PALETTE["muted"], linestyle=":", linewidth=1.3, zorder=2)
    ax0.text(
        warmdown_tok_b + 0.15,
        0.945,
        "LR warmdown\nstart (35%)",
        fontsize=8.0,
        color=PALETTE["subtext"],
        va="top",
    )

    ax0.scatter([tokens_b[-1]], [val_bpb[-1]], s=65, color=PALETTE["read_xsa"], edgecolor="#FFFFFF", linewidth=1.2, zorder=6)
    ax0.annotate(
        f"Final Step {base['final_step']:,}\nval_bpb = {base['final_val_bpb']:.4f}",
        xy=(tokens_b[-1], val_bpb[-1]),
        xytext=(tokens_b[-1] - 3.3, val_bpb[-1] + 0.042),
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["read_xsa"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["read_xsa"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=PALETTE["read_xsa"], lw=0.9),
    )

    ax0.set_xlim(0.0, 12.6)
    ax0.set_ylim(0.71, 0.99)
    ax0.set_xlabel("Tokens Trained (Billions)")
    ax0.set_ylabel("Validation BPB (lower is better)")
    ax0.set_title("Validation BPB Convergence (0.26B → 12.00B Tokens)")
    ax0.grid(True, linestyle="--", alpha=0.28)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Inset showing full 0..12B trajectory including Step 0 (3.1714)
    ax_in = ax0.inset_axes([0.53, 0.56, 0.44, 0.37])
    ax_in.plot(tokens_b, val_bpb, "-", color=PALETTE["read_xsa"], lw=1.6)
    ax_in.scatter([0.0], [val_bpb[0]], color=PALETTE["d8more"], s=25, zorder=5)
    ax_in.text(0.45, val_bpb[0] - 0.15, f"Step 0:\n{val_bpb[0]:.2f}", fontsize=7.2, color=PALETTE["text"], va="top")
    ax_in.set_title("Full Curve (Step 0–22,888)", fontsize=8.0, fontweight="bold", pad=3)
    ax_in.set_xlim(-0.4, 12.5)
    ax_in.set_ylim(0.60, 3.35)
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(True, linestyle=":", alpha=0.3)

    # Summary + Chat SFT box in bottom-left of ax0
    sft_box_text = (
        f"Hardware: {prod['hardware']['gpu_type']} (BF16, B_dev=8)\n"
        f"Base: {base['tokens_trained']/1e9:.2f}B tok · MFU {base['min_mfu_pct']:.1f}–{base['max_mfu_pct']:.1f}% "
        f"({base['train_s']/3600:.1f}h train / {base['wall_s']/3600:.1f}h wall)\n"
        f"Chat SFT (Step {sft['final_step']}): val_bpb = {sft['final_val_bpb']:.4f} (ChatCORE n/a in meta)"
    )
    ax0.text(
        0.025,
        0.035,
        sft_box_text,
        transform=ax0.transAxes,
        fontsize=7.8,
        color=PALETTE["text"],
        va="bottom",
        ha="left",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_card"], edgecolor=PALETTE["border"], lw=1.0),
    )

    # Right panel: CORE Score vs GPT-2 124M baseline
    ax1.plot(
        core_tokens_b,
        core_scores,
        "-o",
        color=PALETTE["read_xsa"],
        linewidth=2.2,
        markersize=5.8,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        label="gpt2_loop_d1024 CORE (22-task centered)",
        zorder=4,
    )
    gpt2_core = base["gpt2_124m_reference_core"]
    ax1.axhline(
        gpt2_core,
        color=PALETTE["regressed"],
        linestyle="--",
        linewidth=1.8,
        label=f"GPT-2 124M Reference CORE ({gpt2_core:.4f})",
        zorder=3,
    )
    ax1.axvline(warmdown_tok_b, color=PALETTE["muted"], linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(warmdown_tok_b + 0.15, 0.144, "LR warmdown\nstart", fontsize=8.0, color=PALETTE["subtext"], va="bottom")

    # Annotate select milestones cleanly
    ax1.annotate(
        f"{core_scores[0]:.4f}",
        xy=(core_tokens_b[0], core_scores[0]),
        xytext=(core_tokens_b[0] + 0.35, core_scores[0] - 0.008),
        fontsize=8.0,
        color=PALETTE["read_xsa"],
        fontweight="bold",
    )
    idx_12k = 5  # step 12000
    ax1.annotate(
        f"{core_scores[idx_12k]:.4f} (6.3B)",
        xy=(core_tokens_b[idx_12k], core_scores[idx_12k]),
        xytext=(core_tokens_b[idx_12k] - 0.1, core_scores[idx_12k] + 0.011),
        fontsize=7.9,
        color=PALETTE["read_xsa"],
        ha="center",
        arrowprops=dict(arrowstyle="-", color=PALETTE["read_xsa"], lw=0.9),
    )
    ax1.scatter([core_tokens_b[-1]], [core_scores[-1]], s=75, color=PALETTE["read_xsa"], edgecolor="#FFFFFF", linewidth=1.2, zorder=6)
    pct_gpt2 = base["final_core_metric"] / gpt2_core * 100.0
    ax1.annotate(
        f"Final CORE = {base['final_core_metric']:.4f}\n({pct_gpt2:.1f}% of GPT-2 124M)",
        xy=(core_tokens_b[-1], core_scores[-1]),
        xytext=(9.0, 0.193),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["read_xsa"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["read_xsa"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=PALETTE["read_xsa"], lw=0.9),
    )

    # Top final per-task CORE highlights box
    per_task = base["final_core_per_task_centered"]
    top_tasks = sorted(per_task.items(), key=lambda kv: kv[1], reverse=True)[:5]
    task_summary = "Top Final CORE Centered Tasks:\n" + " · ".join(f"{k}: {v*100:.1f}%" for k, v in top_tasks[:3]) + "\n" + " · ".join(f"{k}: {v*100:.1f}%" for k, v in top_tasks[3:])
    ax1.text(
        0.975,
        0.035,
        task_summary,
        transform=ax1.transAxes,
        fontsize=7.5,
        color=PALETTE["text"],
        va="bottom",
        ha="right",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["bg_card"], edgecolor=PALETTE["border"], lw=1.0),
    )

    ax1.set_xlim(0.4, 12.6)
    ax1.set_ylim(0.135, 0.273)
    ax1.set_xlabel("Tokens Trained (Billions)")
    ax1.set_ylabel("CORE Centered Score (higher is better)")
    ax1.set_title("CORE Evaluation Trajectory vs. GPT-2 124M Baseline")
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Phase 1A-2B Ablations & Phase 3 Scaling Confirmation
# ---------------------------------------------------------------------------
def plot_ablation_and_scaling(summary: dict, out_path: Path) -> None:
    p1_arms = {a["arm"]: a for a in summary["phase1a_2a_2b_d384_seq512"]["arms"]}
    p3 = summary["phase3_d512_seq2048_3seed"]
    p3_agg = p3["aggregated"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2), dpi=300)
    fig.suptitle(
        "NanoLoop Mechanism Ablations (d=384, seq=512) & 3-Seed Scaling Confirmation (d=512, seq=2048)",
        y=0.985,
    )

    # --- Panel A: Phase 1A-2B Recovery % ---
    axA = axes[0, 0]
    order_a = [
        ("Best_Combo_v1", "Best_Combo (v1)", PALETTE["regressed"], "buggy init + delay"),
        ("DelayedRec", "DelayedRec", PALETTE["regressed"], "drop delayed_loop"),
        ("L2_NormLoRA", "L2_NormLoRA", PALETTE["regressed"], "3 bugs diagnosed"),
        ("VE_ctrl", "VE_ctrl", PALETTE["muted"], "no Pass-2 VE"),
        ("L2", "L2 (vanilla loop)", PALETTE["l2"], "baseline loop"),
        ("Read_v1", "Read_v1 (+387p)", PALETTE["read_v1"], "convex Read"),
        ("L2_XSA", "L2_XSA (+0p)", PALETTE["l2_xsa"], "zero-param XSA"),
        ("Read_XSA_LoRA_v2", "Read_XSA_LoRA_v2", PALETTE["lora_v2"], "fix proven −0.0093"),
        ("Read_XSA", "Read_XSA (+387p)", PALETTE["read_xsa"], "110.5% synergy"),
    ]
    y_pos = np.arange(len(order_a))
    h = 0.36
    val_recs = [p1_arms[k]["recovery_val_pct"] for k, _, _, _ in order_a]
    held_recs = [p1_arms[k]["recovery_heldout_pct"] for k, _, _, _ in order_a]
    colors_a = [c for _, _, c, _ in order_a]

    axA.barh(y_pos + h / 2, val_recs, height=h, color=colors_a, alpha=0.92)
    axA.barh(y_pos - h / 2, held_recs, height=h, color=colors_a, alpha=0.48, edgecolor=colors_a, linewidth=0.9, hatch="//")

    d8more_p1 = p1_arms["D8more"]
    l_d8m_v = axA.axvline(d8more_p1["recovery_val_pct"], color=PALETTE["d8more"], linestyle="--", lw=1.6, zorder=2)
    l_d8m_h = axA.axvline(d8more_p1["recovery_heldout_pct"], color=PALETTE["d8more"], linestyle=":", lw=1.5, zorder=2)

    for idx, (k, _, _, tag) in enumerate(order_a):
        vmax = max(val_recs[idx], held_recs[idx])
        axA.text(
            vmax + 1.0,
            y_pos[idx],
            f"{val_recs[idx]:.1f}% / {held_recs[idx]:.1f}% ({tag})",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if k == "Read_XSA" else "normal",
            color=PALETTE["read_xsa"] if k == "Read_XSA" else PALETTE["text"],
            bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=5,
        )

    axA.set_yticks(y_pos)
    axA.set_yticklabels([lbl for _, lbl, _, _ in order_a], fontsize=8.6)
    axA.set_xlim(0, 96)
    axA.set_xlabel("Recovery of D8 → D12 Gap (%)  [500M tok unless noted]")
    axA.set_title("A. Phase 1A–2B Mechanism Ablations (d=384, seq=512)")
    axA.grid(True, axis="x", linestyle="--", alpha=0.28)
    leg_a = [
        patches.Patch(facecolor="#475569", alpha=0.92, label="val_bpb Recovery % (solid)"),
        patches.Patch(facecolor="#475569", alpha=0.45, edgecolor="#475569", hatch="//", label="heldout_bpb Recovery % (hatched)"),
        l_d8m_v,
        l_d8m_h,
    ]
    labels_a = [
        "val_bpb Recovery % (solid)",
        "heldout_bpb Recovery % (hatched)",
        f"D8more 711.6M tok ({d8more_p1['recovery_val_pct']:.1f}% val)",
        f"D8more ({d8more_p1['recovery_heldout_pct']:.1f}% heldout)",
    ]
    axA.legend(leg_a, labels_a, loc="lower right", fontsize=7.5, frameon=True, framealpha=0.96)

    # --- Panel B: Phase 3 Doc-Iso vs Flat Recovery % ---
    axB = axes[0, 1]
    metrics_b = [
        ("val_bpb", "val\n(Doc-Iso)"),
        ("heldout_bpb", "heldout\n(Doc-Iso)"),
        ("val_flat", "val_flat\n(seq=2048)"),
        ("heldout_flat", "heldout_flat\n(seq=2048)"),
    ]
    arms_b = [
        ("L2", "L2 (50.3M, 600M tok)", PALETTE["l2"]),
        ("D8more", "D8more (50.3M, 872.7M tok)", PALETTE["d8more"]),
        ("Read_XSA", "Read_XSA (50.3M, 600M tok)", PALETTE["read_xsa"]),
    ]
    x_b = np.arange(len(metrics_b))
    w_b = 0.25
    for idx, (arm_key, arm_lbl, col) in enumerate(arms_b):
        means = [p3_agg[arm_key]["recovery_pct"][m] for m, _ in metrics_b]
        stds = [p3_agg[arm_key]["recovery_pct"][f"{m}_per_seed_std"] for m, _ in metrics_b]
        offset = (idx - 1) * w_b
        bars = axB.bar(
            x_b + offset,
            means,
            width=w_b,
            yerr=stds,
            capsize=3.5,
            color=col,
            alpha=0.92,
            edgecolor="#FFFFFF",
            linewidth=0.7,
            label=arm_lbl,
            error_kw=dict(ecolor="#1E293B", lw=1.1),
            zorder=4,
        )
        for j, b in enumerate(bars):
            y_txt = means[j] + stds[j] + 1.8
            if arm_key == "Read_XSA" and j == 2:
                y_txt = 102.0
            axB.text(
                b.get_x() + b.get_width() / 2,
                y_txt,
                f"{means[j]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if arm_key == "Read_XSA" else "normal",
                color=col if arm_key == "Read_XSA" else PALETTE["text"],
                bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                zorder=5,
            )

    axB.axhline(100.0, color=PALETTE["d12"], linestyle="--", lw=1.6, label="D12 Anchor (71.3M params = 100%)")
    axB.set_xticks(x_b)
    axB.set_xticklabels([lbl for _, lbl in metrics_b], fontsize=8.8)
    axB.set_ylim(0, 118)
    axB.set_ylabel("Recovery of D8 → D12 Gap (% ± SD, n=3 seeds)")
    axB.set_title("B. Phase 3 Scaling: Doc-Iso vs. Flat Recovery (d=512, seq=2048)")
    axB.grid(True, axis="y", linestyle="--", alpha=0.28)
    axB.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.95)

    # --- Panel C: Cross-Document Bleed ---
    axC = axes[1, 0]
    arms_c = ["D8", "D12", "L2", "D8more", "Read_XSA"]
    cols_c = [PALETTE["d8"], PALETTE["d12"], PALETTE["l2"], PALETTE["d8more"], PALETTE["read_xsa"]]
    x_c = np.arange(len(arms_c))
    w_c = 0.34
    bleed_val_m = [p3_agg[a]["bleed_val"]["mean"] * 1000 for a in arms_c]
    bleed_val_s = [p3_agg[a]["bleed_val"]["std"] * 1000 for a in arms_c]
    bleed_h_m = [p3_agg[a]["bleed_heldout"]["mean"] * 1000 for a in arms_c]
    bleed_h_s = [p3_agg[a]["bleed_heldout"]["std"] * 1000 for a in arms_c]

    b1 = axC.bar(x_c - w_c / 2, bleed_val_m, width=w_c, yerr=bleed_val_s, capsize=3.5, color=cols_c, alpha=0.92, label="val bleed (mBPB)", error_kw=dict(ecolor="#1E293B", lw=1.1), zorder=4)
    b2 = axC.bar(x_c + w_c / 2, bleed_h_m, width=w_c, yerr=bleed_h_s, capsize=3.5, color=cols_c, alpha=0.50, edgecolor=cols_c, hatch="//", label="heldout bleed (mBPB)", error_kw=dict(ecolor="#1E293B", lw=1.1), zorder=4)

    for j in range(len(arms_c)):
        axC.text(b1[j].get_x() + b1[j].get_width() / 2, bleed_val_m[j] + bleed_val_s[j] + 0.55, f"{bleed_val_m[j]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if arms_c[j] == "Read_XSA" else "normal")
        axC.text(b2[j].get_x() + b2[j].get_width() / 2, bleed_h_m[j] + bleed_h_s[j] + 0.55, f"{bleed_h_m[j]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if arms_c[j] == "Read_XSA" else "normal")

    d12_bleed_v = p3_agg["D12"]["bleed_val"]["mean"]
    d8m_bleed_v = p3_agg["D8more"]["bleed_val"]["mean"]
    rx_bleed_v = p3_agg["Read_XSA"]["bleed_val"]["mean"]
    pct_vs_d12 = (1.0 - rx_bleed_v / d12_bleed_v) * 100.0
    pct_vs_d8m = (1.0 - rx_bleed_v / d8m_bleed_v) * 100.0
    axC.annotate(
        f"XSA cuts cross-doc bleed:\n−{pct_vs_d12:.1f}% vs D12 | −{pct_vs_d8m:.1f}% vs D8more",
        xy=(4.0, bleed_h_m[4] + 1.2),
        xytext=(2.55, 31.2),
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["read_xsa"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["read_xsa"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=PALETTE["read_xsa"], lw=0.9),
    )

    axC.set_xticks(x_c)
    axC.set_xticklabels(arms_c, fontsize=9.2, fontweight="bold")
    axC.set_ylim(0, 35.5)
    axC.set_ylabel("Cross-Doc Bleed: (BPB_flat − BPB_doc_iso) × 1000")
    axC.set_title("C. Cross-Document Attention Bleed at seq=2048 (lower = less bleed)")
    axC.grid(True, axis="y", linestyle="--", alpha=0.28)
    axC.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    # --- Panel D: Positive Scaling Shift ---
    axD = axes[1, 1]
    sc = summary["scaling_shift"]
    categories_d = [
        "Read_XSA\nvs L2 (val)",
        "Read_XSA\nvs L2 (held)",
        "Read_XSA vs\nD8more (val_flat)",
        "Read_XSA vs\nD8more (held_flat)",
    ]
    small_mbpb = [
        -sc["read_xsa_vs_l2_delta_val"]["d384_seq512"] * 1000,
        -sc["read_xsa_vs_l2_delta_heldout"]["d384_seq512"] * 1000,
        -sc["read_xsa_vs_d8more_flat_val"]["d384_seq512"] * 1000,
        -sc["read_xsa_vs_d8more_flat_heldout"]["d384_seq512"] * 1000,
    ]
    large_mbpb = [
        -sc["read_xsa_vs_l2_delta_val"]["d512_seq2048"] * 1000,
        -sc["read_xsa_vs_l2_delta_heldout"]["d512_seq2048"] * 1000,
        -sc["read_xsa_vs_d8more_flat_val"]["d512_seq2048"] * 1000,
        -sc["read_xsa_vs_d8more_flat_heldout"]["d512_seq2048"] * 1000,
    ]
    gain_labels = [
        f"+{(large_mbpb[0]/small_mbpb[0]-1)*100:.1f}%",
        f"+{(large_mbpb[1]/small_mbpb[1]-1)*100:.1f}%",
        f"{large_mbpb[2]/small_mbpb[2]:.1f}×",
        f"{large_mbpb[3]/small_mbpb[3]:.1f}×",
    ]
    x_d = np.arange(len(categories_d))
    w_d = 0.34
    bd1 = axD.bar(x_d - w_d / 2, small_mbpb, width=w_d, color="#93C5FD", edgecolor=PALETTE["read_xsa"], lw=1.0, label="d=384, seq=512 (500M tok, 1 seed)")
    bd2 = axD.bar(x_d + w_d / 2, large_mbpb, width=w_d, color=PALETTE["read_xsa"], label="d=512, seq=2048 (600M tok, 3-seed mean)")

    for j in range(len(categories_d)):
        axD.text(bd1[j].get_x() + bd1[j].get_width() / 2, small_mbpb[j] + 0.18, f"{small_mbpb[j]:.2f}", ha="center", va="bottom", fontsize=7.6, color=PALETTE["subtext"])
        axD.text(bd2[j].get_x() + bd2[j].get_width() / 2, large_mbpb[j] + 0.18, f"{large_mbpb[j]:.2f}\n({gain_labels[j]})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["read_xsa"])

    # Inset/callout for doc-iso recovery shift
    shift_note = (
        f"Doc-Isolated Recovery Shift (d=384,512 → d=512,2048):\n"
        f"• Read_XSA val: {sc['read_xsa_doc_iso_recovery_val_pct']['d384_seq512']:.2f}% → {sc['read_xsa_doc_iso_recovery_val_pct']['d512_seq2048']:.2f}% (+{sc['read_xsa_doc_iso_recovery_val_pct']['d512_seq2048']-sc['read_xsa_doc_iso_recovery_val_pct']['d384_seq512']:.2f} pp)\n"
        f"• Read_XSA heldout: {sc['read_xsa_doc_iso_recovery_heldout_pct']['d384_seq512']:.2f}% → {sc['read_xsa_doc_iso_recovery_heldout_pct']['d512_seq2048']:.2f}% (+{sc['read_xsa_doc_iso_recovery_heldout_pct']['d512_seq2048']-sc['read_xsa_doc_iso_recovery_heldout_pct']['d384_seq512']:.2f} pp)\n"
        f"• Read off penalty: +{sc['read_xsa_off_penalty']['d384_seq512']*1000:.1f} → +{sc['read_xsa_off_penalty']['d512_seq2048']*1000:.1f} mBPB ({sc['read_xsa_off_penalty']['d512_seq2048']/sc['read_xsa_off_penalty']['d384_seq512']:.2f}×)"
    )
    axD.text(
        0.03,
        0.96,
        shift_note,
        transform=axD.transAxes,
        fontsize=7.7,
        color=PALETTE["text"],
        va="top",
        ha="left",
        linespacing=1.36,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_card"], edgecolor=PALETTE["border"], lw=1.0),
    )

    axD.set_xticks(x_d)
    axD.set_xticklabels(categories_d, fontsize=8.4)
    axD.set_ylim(0, 12.6)
    axD.set_ylabel("Read_XSA Advantage Gain (mBPB = −ΔBPB × 1000)")
    axD.set_title("D. Positive Scaling Trend (d=384, seq=512 → d=512, seq=2048)")
    axD.grid(True, axis="y", linestyle="--", alpha=0.28)
    axD.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.96)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Mechanistic Diagnostics (Logit Lens + Interventions + Weights)
# ---------------------------------------------------------------------------
def plot_mechanistic_diagnostics(summary: dict, out_path: Path) -> None:
    p1_arms = {a["arm"]: a for a in summary["phase1a_2a_2b_d384_seq512"]["arms"]}
    p3_diag = summary["phase3_d512_seq2048_3seed"]["mechanistic_diagnostics"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8), dpi=300)
    fig.suptitle(
        "Mechanistic Diagnostics: Per-Loop Logit Lens Refinement & Causal Read Interventions",
        y=0.985,
    )

    # Shared row list for Panels A & B
    diag_rows = [
        ("DelayedRec (d=384)", p1_arms["DelayedRec"]["logit_lens"], PALETTE["regressed"]),
        ("VE_ctrl (d=384, no P2 VE)", p1_arms["VE_ctrl"]["logit_lens"], PALETTE["muted"]),
        ("L2 (d=384)", p1_arms["L2"]["logit_lens"], PALETTE["l2"]),
        ("Read_v1 (d=384)", p1_arms["Read_v1"]["logit_lens"], PALETTE["read_v1"]),
        ("L2_XSA (d=384)", p1_arms["L2_XSA"]["logit_lens"], PALETTE["l2_xsa"]),
        ("Read_XSA (d=384)", p1_arms["Read_XSA"]["logit_lens"], "#3B82F6"),
        ("L2 (d=512, 3-seed)", {k: v["mean"] for k, v in p3_diag["L2"]["summary"].items() if isinstance(v, dict) and "mean" in v}, PALETTE["l2"]),
        ("Read_XSA (d=512, 3-seed)", {k: v["mean"] for k, v in p3_diag["Read_XSA"]["summary"].items() if isinstance(v, dict) and "mean" in v}, PALETTE["read_xsa"]),
    ]

    # --- Panel A: Logit Lens Pass 1 -> Pass 2 BPB ---
    axA = axes[0, 0]
    y_a = np.arange(len(diag_rows))
    for i, (lbl, d, col) in enumerate(diag_rows):
        p1, p2, db = d["bpb_pass1"], d["bpb_pass2"], d["delta_bpb"]
        axA.plot([p2, p1], [y_a[i], y_a[i]], color=col, lw=2.4, alpha=0.85, zorder=3)
        axA.scatter([p1], [y_a[i]], s=62, facecolor="#FFFFFF", edgecolor=col, linewidth=1.8, zorder=5)
        axA.scatter([p2], [y_a[i]], s=65, facecolor=col, edgecolor="#FFFFFF", linewidth=1.0, zorder=6)
        axA.annotate(
            "",
            xy=(p2 + 0.008, y_a[i]),
            xytext=(p1 - 0.008, y_a[i]),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.4, shrinkA=0, shrinkB=0),
            zorder=4,
        )
        suffix = f" ({db:.3f}±{p3_diag['Read_XSA']['summary']['delta_bpb']['std']:.3f})" if "Read_XSA (d=512" in lbl else f" ({db:.3f})"
        axA.text(p1 + 0.011, y_a[i], f"Δ={suffix.strip(' ()')}", va="center", ha="left", fontsize=7.9, fontweight="bold" if "Read_XSA (d=512" in lbl else "normal", color=col if "Read_XSA (d=512" in lbl else PALETTE["text"])

    axA.set_yticks(y_a)
    axA.set_yticklabels([r[0] for r in diag_rows], fontsize=8.5)
    axA.set_xlim(0.95, 1.56)
    axA.set_xlabel("Logit Lens Bits-Per-Byte (Pass 1 hollow → Pass 2 filled)")
    axA.set_title("A. Per-Loop Logit Lens: Pass-2 BPB Refinement (Δbpb)")
    axA.grid(True, axis="x", linestyle="--", alpha=0.28)
    leg_a_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor=PALETTE["read_xsa"], markeredgewidth=1.8, markersize=7.5, label="Pass 1 BPB"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["read_xsa"], markeredgecolor="#FFFFFF", markersize=8.0, label="Pass 2 BPB"),
    ]
    axA.legend(handles=leg_a_handles, loc="lower right", frameon=True, framealpha=0.95)

    # --- Panel B: Wrong->Right vs Right->Wrong ---
    axB = axes[0, 1]
    w2r = [d["wrong_to_right_pct"] for _, d, _ in diag_rows]
    r2w = [-d["right_to_wrong_pct"] for _, d, _ in diag_rows]
    net = [d["net_acc_gain_pct"] for _, d, _ in diag_rows]
    ratio = [d["wrong_to_right_pct"] / d["right_to_wrong_pct"] for _, d, _ in diag_rows]
    cols_b = [c for _, _, c in diag_rows]

    axB.barh(y_a, w2r, height=0.58, color=cols_b, alpha=0.90)
    axB.barh(y_a, r2w, height=0.58, color=PALETTE["regressed"], alpha=0.72)
    axB.axvline(0.0, color=PALETTE["text"], lw=1.0)

    for i, (lbl, _, col) in enumerate(diag_rows):
        axB.text(w2r[i] + 0.35, y_a[i], f"Net +{net[i]:.2f}% ({ratio[i]:.2f}×)", va="center", ha="left", fontsize=7.8, fontweight="bold" if "Read_XSA (d=512" in lbl else "normal", color=col if "Read_XSA (d=512" in lbl else PALETTE["text"])
        axB.text(r2w[i] - 0.3, y_a[i], f"{abs(r2w[i]):.1f}%", va="center", ha="right", fontsize=7.3, color=PALETTE["regressed"])

    axB.set_yticks(y_a)
    axB.set_yticklabels([r[0] for r in diag_rows], fontsize=8.5)
    axB.set_xlim(-6.0, 27.5)
    axB.set_xlabel("Pass-2 Top-1 Token Flip Breakdown (%)")
    axB.set_title("B. Top-1 Prediction Repair: Wrong→Right vs. Right→Wrong")
    axB.grid(True, axis="x", linestyle="--", alpha=0.28)
    leg_b_handles = [
        patches.Patch(facecolor=PALETTE["read_xsa"], alpha=0.90, label="Wrong → Right (%)"),
        patches.Patch(facecolor=PALETTE["regressed"], alpha=0.72, label="Right → Wrong (%)"),
    ]
    axB.legend(handles=leg_b_handles, loc="lower right", frameon=True, framealpha=0.95)

    # --- Panel C: Strictly Monotonic Causal Read Interventions (3 seeds) ---
    axC = axes[1, 0]
    modes = ["normal", "shuffle", "static", "off"]
    x_m = np.arange(len(modes))

    # Plot each Phase 3 seed
    seed_styles = [
        (42, "o", "--", "#60A5FA"),
        (137, "s", "--", "#3B82F6"),
        (3407, "^", "--", "#1E40AF"),
    ]
    rx_p3_seeds = p3_diag["Read_XSA"]["per_seed"]
    for idx, (seed_num, mk, ls, col) in enumerate(seed_styles):
        row = rx_p3_seeds[idx]
        vals = [0.0] + [row["interventions_delta_vs_normal"][m] * 1000 for m in modes[1:]]
        axC.plot(x_m, vals, marker=mk, linestyle=ls, lw=1.35, markersize=5.5, color=col, alpha=0.80, label=f"Read_XSA d=512 (seed {seed_num})")

    # Bold 3-seed mean ± SD
    p3_int_sum = p3_diag["Read_XSA"]["summary"]["interventions_delta_vs_normal"]
    mean_vals = [0.0] + [p3_int_sum[m]["mean"] * 1000 for m in modes[1:]]
    std_vals = [0.0] + [p3_int_sum[m]["std"] * 1000 for m in modes[1:]]
    axC.errorbar(
        x_m,
        mean_vals,
        yerr=std_vals,
        color=PALETTE["read_xsa"],
        lw=2.8,
        marker="D",
        markersize=6.8,
        capsize=4.5,
        label="Read_XSA d=512 (3-seed mean ± SD)",
        zorder=6,
    )
    for j in range(1, len(modes)):
        y_lbl = max(mean_vals[j] + std_vals[j], 13.5 if j == 1 else 0.0) + 2.8
        axC.text(
            x_m[j],
            y_lbl,
            f"+{mean_vals[j]:.1f}±{std_vals[j]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["read_xsa"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.9),
            zorder=7,
        )

    # Phase 1A Read_v1 reference
    rv1_int = p1_arms["Read_v1"]["interventions"]
    rv1_vals = [0.0] + [(rv1_int[m] - rv1_int["normal"]) * 1000 for m in modes[1:]]
    axC.plot(x_m, rv1_vals, marker="v", linestyle=":", lw=2.0, markersize=5.8, color=PALETTE["d8more"], label="Read_v1 d=384 (seed 42 ref)")

    axC.text(
        0.03,
        0.96,
        "Strict Monotonicity on 3/3 Phase 3 Seeds:\n"
        "normal (0) < shuffle (+11.0) < static (+45.0) < off (+74.3 mBPB)\n"
        "Proves both content-dependent routing (vs shuffle) & boundary recall.",
        transform=axC.transAxes,
        fontsize=7.7,
        color=PALETTE["text"],
        va="top",
        ha="left",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["bg_card"], edgecolor=PALETTE["border"], lw=1.0),
    )

    axC.set_xticks(x_m)
    axC.set_xticklabels(["normal\n(learned)", "shuffle\n(permute B×T)", "static\n(drop query q)", "off\n(bypass Read)"], fontsize=8.6)
    axC.set_ylim(-3, 108)
    axC.set_ylabel("Validation Degradation ΔBPB × 1000 (mBPB)")
    axC.set_title("C. Monotonic Causal Read Interventions Across All 3 Seeds")
    axC.grid(True, linestyle="--", alpha=0.28)
    axC.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=7.5, frameon=True, framealpha=0.95)

    # --- Panel D: Emergent Read Weights ---
    axD = axes[1, 1]
    rw_rows = [
        ("Init (b = [−6, −6, 0])", [0.0025, 0.0025, 0.9950]),
        ("Read_v1 (d=384, seed 42)", p1_arms["Read_v1"]["logit_lens"]["read_weights_mean"]),
        ("Read_XSA (d=384, seed 42)", p1_arms["Read_XSA"]["logit_lens"]["read_weights_mean"]),
        ("Read_XSA (d=512, seed 42)", rx_p3_seeds[0]["read_weights_mean"]),
        ("Read_XSA (d=512, seed 137)", rx_p3_seeds[1]["read_weights_mean"]),
        ("Read_XSA (d=512, seed 3407)", rx_p3_seeds[2]["read_weights_mean"]),
        (
            "Read_XSA (d=512, 3-Seed Mean)",
            [
                p3_diag["Read_XSA"]["summary"]["read_weights_mean"]["h_pre"]["mean"],
                p3_diag["Read_XSA"]["summary"]["read_weights_mean"]["h_mid"]["mean"],
                p3_diag["Read_XSA"]["summary"]["read_weights_mean"]["h_p1"]["mean"],
            ],
        ),
    ]
    y_d = np.arange(len(rw_rows))
    w_pre = np.array([w[0] for _, w in rw_rows])
    w_mid = np.array([w[1] for _, w in rw_rows])
    w_p1 = np.array([w[2] for _, w in rw_rows])

    axD.barh(y_d, w_pre, height=0.58, color=PALETTE["read_xsa"], alpha=0.92, label="h_pre (pre-loop boundary)")
    axD.barh(y_d, w_mid, left=w_pre, height=0.58, color=PALETTE["d8more"], alpha=0.92, label="h_mid (mid-Pass 1)")
    axD.barh(y_d, w_p1, left=w_pre + w_mid, height=0.58, color="#CBD5E1", edgecolor="#475569", lw=0.7, label="h_p1 (end of Pass 1)")

    for i, (lbl, w) in enumerate(rw_rows):
        if w[0] >= 0.08:
            axD.text(w[0] / 2, y_d[i], f"{w[0]:.3f}", va="center", ha="center", fontsize=8.0, fontweight="bold", color="#FFFFFF")
        if w[1] >= 0.05:
            axD.text(w[0] + w[1] / 2, y_d[i], f"{w[1]:.3f}", va="center", ha="center", fontsize=7.6, fontweight="bold", color="#FFFFFF")
        axD.text(w[0] + w[1] + w[2] / 2, y_d[i], f"{w[2]:.3f}", va="center", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["text"])
        if "d=512" in lbl:
            axD.text(1.015, y_d[i], "h_mid < 2e-9", va="center", ha="left", fontsize=7.4, color=PALETTE["subtext"])

    axD.set_yticks(y_d)
    axD.set_yticklabels([r[0] for r in rw_rows], fontsize=8.4)
    axD.set_xlim(0, 1.18)
    axD.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_xlabel("Mean Softmax Read Weight Across Taps [h_pre, h_mid, h_p1]")
    axD.set_title("D. Emergent 2-Tap Boundary Highway (3/3 Seeds Prune h_mid → 0)")
    axD.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=7.8, frameon=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.955])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NanoLoop 300-DPI figures from sanitized results/")
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--results-dir", type=Path, default=repo_root / "results", help="Path to sanitized results directory")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "assets" / "figures", help="Output directory for PNG figures")
    args = parser.parse_args()

    configure_matplotlib()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.results_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    hist_rows = [
        json.loads(line)
        for line in (args.results_dir / "gpt2_loop_d1024_metrics_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    fig1 = args.out_dir / "architecture_read_xsa.png"
    fig2 = args.out_dir / "prod_gpt2_loop_d1024_curves.png"
    fig3 = args.out_dir / "ablation_and_scaling.png"
    fig4 = args.out_dir / "mechanistic_diagnostics.png"

    plot_architecture(summary, fig1)
    plot_production_curves(summary, hist_rows, fig2)
    plot_ablation_and_scaling(summary, fig3)
    plot_mechanistic_diagnostics(summary, fig4)

    for p in (fig1, fig2, fig3, fig4):
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
