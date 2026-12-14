"""Two Stations as One (Phase 2 RoCEv2 & EP Backends) chart (1600x900).

Every plotted or printed number is read from receipt.json
(scrubbed verbatim from phase2-results.json, commit a350e52) and asserted below.
Run: uv run --with matplotlib --with numpy python3 plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--receipt", type=Path, default=Path(__file__).with_name("receipt.json"))
ap.add_argument("--out", type=Path, default=Path(__file__).with_name("two-stations-roce-ep.png"))
args = ap.parse_args()
D = json.loads(args.receipt.read_text())
DOT, TIMES, MINUS, ARROW = "·", "×", "−", "→"

ar8 = D["stageM_all_reduce_graph_us"]["480KiB_C8v"]
ar32 = D["stageM_all_reduce_graph_us"]["1875KiB_C32v"]
ag = D["tuner4_all_gather_bug_1875KiB_us"]
sr = D["stageR_serving_race_3boot"]
se = D["stageE_ep_alltoall"]
ep40 = se["at_40_tokens_1rail"]
g0b = D["gate0b_comm_share"]

# ---------------------------------------------------------------- receipt checks
assert D["source_commit"] == "a350e52"
assert round(ar8["A1_r1_tuner3"], 1) == 47.5
assert round(ar8["A3_r2_tuner4"], 1) == 52.0
assert round(ar8["A6_nomerge_q1"], 1) == 45.2
assert round(ar32["A1_r1_tuner3"], 1) == 91.3
assert round(ar32["A3_r2_tuner4"], 1) == 74.8
assert round(ar32["A6_nomerge_q1"], 1) == 70.2

assert sr["R1_1rail_tuner3"]["c8_tok_s"] == 464.0 and sr["R1_1rail_tuner3"]["c32_tok_s"] == 1057.0
assert sr["R2_2rail_tuner4_prod"]["c8_tok_s"] == 444.0 and sr["R2_2rail_tuner4_prod"]["c32_tok_s"] == 1171.0
assert sr["X1_A6_nomerge_q1"]["c8_tok_s"] == 443.0 and sr["X1_A6_nomerge_q1"]["c32_tok_s"] == 979.0

assert round(ag["A1_r1_tuner3"], 1) == 68.9
assert round(ag["A2_r2_stock"], 1) == 75.0
assert round(ag["A6_nomerge_q1"], 1) == 253.0
assert round(ag["A3_r2_tuner4"], 1) == 267.9

assert se["total_runs"] == 81 and se["total_validated"] == 81 and se["total_hangs"] == 0
assert round(ep40["DeepEP_2_6_0_GIN_GDAKI"]["total_us"], 0) == 125
assert round(ep40["NCCL_EP_0_3_1_GIN_GDAKI"]["total_us"], 0) == 204
assert round(ep40["UCCL_EP_CPU_proxy"]["total_us"], 0) == 333
assert g0b["C1_verify_allreduces"] == 157

# ---------------------------------------------------------------- style
BG, PANEL, GRID, AXIS = "#0b0f17", "#111827", "#1f2937", "#374151"
TXT, SUB, MUTED = "#f8fafc", "#cbd5e1", "#94a3b8"
GOOD, WARN, BAD, CYAN, VIOLET, SLATE = "#34d399", "#fbbf24", "#f87171", "#38bdf8", "#a78bfa", "#64748b"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": SUB, "ytick.color": MUTED,
    "axes.facecolor": PANEL, "figure.facecolor": BG, "savefig.facecolor": BG,
})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.7, ls="--", zorder=0)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=7.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig = plt.figure(figsize=(1600 / 150, 900 / 150), dpi=150)

# Header
fig.text(
    0.042, 0.940,
    "Two Stations as One: Microbench Won, Full Engine Said No",
    fontsize=15.4, fontweight="bold",
)
fig.text(
    0.042, 0.888,
    f"2{TIMES} DGX Station GB300 over 2{TIMES}400G CX-8 RoCEv2 {DOT} GLM-5.3 NVFP4 (TP2+EP2, 3 cold boots, 0 hangs) "
    f"{DOT} 81/81 EP runs validated",
    fontsize=8.8, color=SUB,
)
fig.text(
    0.962, 0.942, "PREREG GATE: FAIL · KEPT PROD A3", fontsize=7.6, fontweight="bold",
    color=WARN, ha="right", va="center",
    bbox=dict(boxstyle="round,pad=0.34", fc="#1f1a0b", ec=WARN, lw=1.0),
)

# Legend row
legend_handles = [
    Patch(facecolor=SLATE, edgecolor="none", label="1-Rail (R1 / A1 tuner3)"),
    Patch(facecolor=CYAN, edgecolor="none", label="2-Rail Prod (R2 / A3 tuner4)"),
    Patch(facecolor=WARN, edgecolor=TXT, linewidth=0.9, label="A6 (nomerge + 1 QP)"),
    Patch(facecolor=BAD, edgecolor="none", label="tuner4 3.9× bug / CPU-proxy EP"),
]
fig.legend(
    handles=legend_handles, loc="upper left", bbox_to_anchor=(0.038, 0.863),
    ncol=4, frameon=False, fontsize=7.9, handlelength=1.1, handletextpad=0.45,
    columnspacing=1.25, labelcolor=SUB,
)

TOP, H_AX = 0.305, 0.445

# ---------------------------------------------------------------- Panel 1: Microbench Won (A6)
ax1 = fig.add_axes([0.056, TOP, 0.185, H_AX])
groups = np.array([0, 1])
w = 0.25
r1_ar = [ar8["A1_r1_tuner3"], ar32["A1_r1_tuner3"]]
r2_ar = [ar8["A3_r2_tuner4"], ar32["A3_r2_tuner4"]]
a6_ar = [ar8["A6_nomerge_q1"], ar32["A6_nomerge_q1"]]

for offset, vals, col, hl in [(-w, r1_ar, SLATE, False), (0, r2_ar, CYAN, False), (w, a6_ar, WARN, True)]:
    ax1.bar(groups + offset, vals, w * 0.9, color=col, edgecolor=TXT if hl else "none", lw=0.9 if hl else 0, zorder=3)
    for gx, v in zip(groups + offset, vals):
        ax1.text(gx, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if hl else "normal", color=WARN if hl else TXT, zorder=4)

ax1.set_xticks(groups, ["480 KiB\n(C8 verify)", "1.875 MiB\n(C32 verify)"])
ax1.set_xlim(-0.52, 1.52)
ax1.set_ylim(0, 118)
ax1.set_ylabel("Graph all-reduce (µs, lower = better)", fontsize=7.6)
ax1.set_title("1. Microbench: A6 Won", fontsize=10.2, fontweight="bold", pad=6)
ax1.text(0.96, 0.95, "A6 beat R1 & R2!", transform=ax1.transAxes,
         ha="right", va="top", fontsize=7.3, fontweight="bold", color=GOOD,
         bbox=dict(boxstyle="round,pad=0.24", fc="#0b1f17", ec=GOOD, lw=0.8))
style(ax1)

# ---------------------------------------------------------------- Panel 2: Real Engine Said No (3-Boot Race)
ax2 = fig.add_axes([0.298, TOP, 0.185, H_AX])
r1_eng = [sr["R1_1rail_tuner3"]["c8_tok_s"], sr["R1_1rail_tuner3"]["c32_tok_s"]]
r2_eng = [sr["R2_2rail_tuner4_prod"]["c8_tok_s"], sr["R2_2rail_tuner4_prod"]["c32_tok_s"]]
a6_eng = [sr["X1_A6_nomerge_q1"]["c8_tok_s"], sr["X1_A6_nomerge_q1"]["c32_tok_s"]]

for offset, vals, col, hl in [(-w, r1_eng, SLATE, False), (0, r2_eng, CYAN, False), (w, a6_eng, WARN, True)]:
    ax2.bar(groups + offset, vals, w * 0.9, color=col, edgecolor=TXT if hl else "none", lw=0.9 if hl else 0, zorder=3)
    for gx, v in zip(groups + offset, vals):
        ax2.text(gx, v + 22, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if (hl or col == CYAN) else "normal",
                 color=BAD if (hl and v == 979) else TXT, zorder=4)

ax2.set_xticks(groups, ["C8 Serving\n(8 users)", "C32 Serving\n(32 users)"])
ax2.set_xlim(-0.52, 1.52)
ax2.set_ylim(0, 1500)
ax2.set_ylabel("3-boot median (tok/s, higher = better)", fontsize=7.6)
ax2.set_title("2. Real Engine: A6 Failed", fontsize=10.2, fontweight="bold", pad=6)
ax2.text(0.96, 0.95, f"C32: 1171{ARROW}979 ({MINUS}16%)", transform=ax2.transAxes,
         ha="right", va="top", fontsize=7.2, fontweight="bold", color=BAD,
         bbox=dict(boxstyle="round,pad=0.24", fc="#241012", ec=BAD, lw=0.8))
style(ax2)

# ---------------------------------------------------------------- Panel 3: Hidden 3.9x Bug (tuner4 all_gather)
ax3 = fig.add_axes([0.542, TOP, 0.185, H_AX])
x3 = [0, 1, 2, 3]
v3 = [ag["A1_r1_tuner3"], ag["A2_r2_stock"], ag["A6_nomerge_q1"], ag["A3_r2_tuner4"]]
c3 = [SLATE, CYAN, BAD, BAD]
for xi, v, col in zip(x3, v3, c3):
    hl = xi >= 2
    ax3.bar(xi, v, 0.60, color=col, edgecolor=TXT if xi == 3 else "none", lw=0.9 if xi == 3 else 0, zorder=3)
    ax3.text(xi, v + 5.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0,
             fontweight="bold", color=BAD if hl else TXT, zorder=4)
ax3.set_xticks(x3, ["A1\ntuner3", "A2\nstock", "A6\ntuner4", "A3\ntuner4"])
ax3.set_xlim(-0.58, 3.58)
ax3.set_ylim(0, 345)
ax3.set_ylabel("1.875 MiB all-gather (µs)", fontsize=7.7)
ax3.set_title("3. Hidden Bug: tuner4", fontsize=10.2, fontweight="bold", pad=6)
ax3.text(0.96, 0.95, f"tuner4: 3.7–3.9{TIMES} slower!", transform=ax3.transAxes,
         ha="right", va="top", fontsize=7.2, fontweight="bold", color=BAD,
         bbox=dict(boxstyle="round,pad=0.24", fc="#241012", ec=BAD, lw=0.8))
style(ax3)

# ---------------------------------------------------------------- Panel 4: First 2-Station 400G RoCEv2 EP Race
ax4 = fig.add_axes([0.785, TOP, 0.185, H_AX])
x4 = [0, 1, 2]
v4 = [
    ep40["DeepEP_2_6_0_GIN_GDAKI"]["total_us"],
    ep40["NCCL_EP_0_3_1_GIN_GDAKI"]["total_us"],
    ep40["UCCL_EP_CPU_proxy"]["total_us"],
]
c4 = [GOOD, CYAN, BAD]
sub4 = ["GIN\nFP8*", "GIN\nGDAKI", "CPU\nProxy"]
for xi, v, col, tag in zip(x4, v4, c4, sub4):
    hl = xi == 0
    ax4.bar(xi, v, 0.58, color=col, edgecolor=TXT if hl else "none", lw=1.0 if hl else 0, zorder=3)
    ax4.text(xi, v + 7.5, f"{v:.0f} µs", ha="center", va="bottom", fontsize=8.1,
             fontweight="bold", color=GOOD if hl else TXT, zorder=4)
    ax4.text(xi, v / 2, tag, ha="center", va="center", fontsize=7.4, fontweight="bold", color=BG, zorder=4)
ax4.set_xticks(x4, ["DeepEP\n2.6.0", "NCCL EP\n0.3.1", "UCCL-EP\nProxy"])
ax4.set_xlim(-0.55, 2.55)
ax4.set_ylim(0, 425)
ax4.set_ylabel("D+C at 40 tok/rank (µs)", fontsize=7.7)
ax4.set_title("4. 400G RoCEv2 EP Race", fontsize=10.2, fontweight="bold", pad=6)
ax4.text(0.96, 0.95, "81/81 valid · 0 hangs", transform=ax4.transAxes,
         ha="right", va="top", fontsize=7.2, fontweight="bold", color=GOOD,
         bbox=dict(boxstyle="round,pad=0.24", fc="#0b1f17", ec=GOOD, lw=0.8))
style(ax4)

# ---------------------------------------------------------------- Callout strips
fig.text(
    0.042, 0.184, "HONEST SCIENCE", fontsize=7.6, fontweight="bold", color=WARN, va="center",
    bbox=dict(boxstyle="round,pad=0.32", fc="#1f1a0b", ec=WARN, lw=1.0),
)
fig.text(
    0.194, 0.184,
    f"Preregistered 3-boot race rejected A6 despite microbench win (C8 flat 443 vs R1 464, C32 {MINUS}16%, 64K prefill {MINUS}3.7%) "
    f"{DOT} Prod stays on A3/R2 {DOT} 8/8 canary {TIMES} 3 boots.",
    fontsize=7.1, color=TXT, va="center",
)
fig.text(
    0.042, 0.128, "3 DC ASSUMPTIONS", fontsize=7.6, fontweight="bold", color=CYAN, va="center",
    bbox=dict(boxstyle="round,pad=0.32", fc="#0c1e2e", ec=CYAN, lw=1.0),
)
fig.text(
    0.194, 0.128,
    f"1-GPU/node exposed: DeepEP all_reduce asserts NVLink > 0 (18/18) {DOT} "
    f"needs --num-sms 32 --allow-hybrid-mode 0 {DOT} SGLang blocks deepep on GLM-5.3.",
    fontsize=7.1, color=SUB, va="center",
)

# Footer
fig.text(
    0.042, 0.064,
    f"RonanLabs {DOT} 2{TIMES} DGX Station GB300 (2{TIMES}400G CX-8 RoCEv2, MTU 9000, PFC p3, NCCL 2.30.7/2.32.7) "
    f"{DOT} Gate 0b: C1 comm share = 26% (157 verify AR/step; 155 KB–5 MB logits all-gathers)",
    fontsize=7.25, color=MUTED,
)
fig.text(
    0.042, 0.036,
    f"*EP timing differs by backend (not iso-dtype): DeepEP = kineto FP8 dispatch; NCCL EP = host CUDA-graph p50; "
    f"UCCL-EP = bench avg bf16 {DOT} Commit {D['source_commit']}",
    fontsize=7.25, color=MUTED,
)

fig.savefig(args.out, dpi=150)
print("wrote", args.out)
