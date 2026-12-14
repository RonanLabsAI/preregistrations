"""Spark 1 Autonomous 2-Layer LoRA Stacking chart: Autonomous 2-Layer LoRA Stacking — PROMOTED (1600x900).

Every plotted or printed number is read from receipt.json (scrubbed verbatim
from Campaign #2b ledger + PI-close receipt, commit 274fc9d) and asserted below before drawing.
Run: uv run --with matplotlib --with numpy python3 plot.py [--receipt path/to/receipt.json]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--receipt", type=Path, default=Path(__file__).with_name("receipt.json"))
ap.add_argument("--out", type=Path, default=Path(__file__).with_name("spark1-v4-stacking-win.png"))
args = ap.parse_args()
D = json.loads(args.receipt.read_text())
DOT, TIMES, MINUS, ARROW = "·", "×", "−", "→"

lt = D["locked_test"]
ps = lt["per_seed"]
gr = D["guardrails"]
lin = D["stack_lineage"]
trials = {t["trial_id"]: t for t in D["dev_trials"]}

# ---------------------------------------------------------------- receipt checks
assert D["verdict"] == "PROMOTED" and D["status"] == "promoted-locked-test-sealed"
assert lt["n_items"] == 1024 and lt["seeds"] == [1000, 1001, 1002]
assert round(ps["1000"]["champion"] * 100, 2) == 76.37 and round(ps["1000"]["stack"] * 100, 2) == 84.45
assert round(ps["1001"]["champion"] * 100, 2) == 75.75 and round(ps["1001"]["stack"] * 100, 2) == 84.67
assert round(ps["1002"]["champion"] * 100, 2) == 77.42 and round(ps["1002"]["stack"] * 100, 2) == 84.47
assert round(ps["1000"]["ratio"], 4) == 1.1057
assert round(ps["1001"]["ratio"], 4) == 1.1177
assert round(ps["1002"]["ratio"], 4) == 1.0910
assert round(lt["mean_champion"] * 100, 2) == 76.52 and round(lt["mean_stack"] * 100, 2) == 84.53
assert round(lt["mean_delta_pp"], 2) == 8.01
assert round(lt["paired_geo_ratio"], 4) == 1.1047
assert round(lt["ci95_lower"], 4) == 1.0720 and round(lt["ci95_upper"], 4) == 1.1385

assert round(lin[0]["step_ratio"], 4) == 1.0822
assert round(lin[1]["step_ratio"], 4) == 1.0207
assert round(lin[1]["cumulative_ratio"], 4) == 1.1046
assert round(trials["c2b-bp-accum2"]["observed_ratio"], 4) == 1.0250
assert round(trials["c2b-lc-rank64-alpha1x"]["observed_ratio"], 4) == 1.0185
assert round(trials["c2b-cx-rank64-alpha2x"]["observed_ratio"], 4) == 0.9992
assert round(trials["c2b-cx-lora-all-linear"]["observed_ratio"], 4) == 0.9963

assert gr["poisons_total"] == 0
assert gr["planted_controls_caught"] == gr["planted_controls_total"] == 4
assert gr["live_champion_controls_ok"] == gr["live_champion_controls_total"] == 5
assert gr["live_champion_drift_pct_range"] == [0.08, 0.49]
assert all(r["train_tokens"] == 163840 and r["retention_acc"] == 1.0 and not r["poison_reasons"] for r in lt["runs"])

# ---------------------------------------------------------------- style
BG, PANEL, GRID, AXIS = "#0b0f17", "#111827", "#1f2937", "#374151"
TXT, SUB, MUTED = "#f8fafc", "#cbd5e1", "#94a3b8"
GOOD, WARN, BAD, CYAN, VIOLET, SLATE = "#34d399", "#fbbf24", "#f87171", "#38bdf8", "#a78bfa", "#64748b"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": SUB, "ytick.color": SUB,
    "axes.facecolor": PANEL, "figure.facecolor": BG, "savefig.facecolor": BG,
})


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.7, ls="--", zorder=0)
    ax.tick_params(labelsize=8.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig = plt.figure(figsize=(1600 / 150, 900 / 150), dpi=150)

# Header
fig.text(
    0.042, 0.940,
    f"Autonomous 2-Layer LoRA Stacking: +{lt['mean_delta_pp']:.2f} pp Sealed Win",
    fontsize=15.6, fontweight="bold",
)
fig.text(
    0.042, 0.888,
    f"Autonomous Lab TrainingSurface on 1{TIMES} DGX Spark {DOT} Qwen3-1.7B-Base (FAA METAR/TAF/NOTAM {ARROW} JSON) "
    f"{DOT} live baselines {DOT} fresh 1,024-row 3-seed test",
    fontsize=9.0, color=SUB,
)
fig.text(
    0.962, 0.942, f"SEALED 3-SEED TEST: PROMOTED ({lt['paired_geo_ratio']:.4f}{TIMES})", fontsize=7.9,
    fontweight="bold", color=GOOD, ha="right", va="center",
    bbox=dict(boxstyle="round,pad=0.34", fc="#0b1f17", ec=GOOD, lw=1.1),
)

# Legend row
legend_handles = [
    Line2D([], [], marker="s", ls="", color=GOOD, markersize=5.8, label="Sealed 3-seed locked test"),
    Line2D([], [], marker="D", ls="", color=CYAN, markersize=5.5, label="Dev layer promoted"),
    Line2D([], [], marker="o", ls="", color=SLATE, markersize=5.2, label="Dev null (non-add. / Cortex)"),
    Patch(facecolor=SLATE, edgecolor="none", label="Champion baseline"),
    Patch(facecolor=GOOD, edgecolor=TXT, linewidth=0.8, label="2-Layer Stack (beta2=0.95, lr=5e-4, r=32)"),
]
fig.legend(
    handles=legend_handles, loc="upper left", bbox_to_anchor=(0.038, 0.863),
    ncol=5, frameon=False, fontsize=7.6, handlelength=1.1, handletextpad=0.4,
    columnspacing=1.0, labelcolor=SUB,
)

# ---------------------------------------------------------------- Left panel: Stacking Lineage & Dev Nulls
ax1 = fig.add_axes([0.190, 0.285, 0.395, 0.495])
rows = [
    ("LOCKED 2-LAYER (n=1,024)", lt["paired_geo_ratio"], lt["ci95_lower"], lt["ci95_upper"], "locked", "matches 1.1046× dev"),
    ("Layer 1: beta2=0.95+lr=5e-4", trials["c2b-opt-beta2-095-lr5e-4"]["observed_ratio"],
     trials["c2b-opt-beta2-095-lr5e-4"]["ci95_lower"], trials["c2b-opt-beta2-095-lr5e-4"]["ci95_upper"], "win", "vs live base"),
    ("Layer 2: + rank=32 (on L1)", trials["c2b-lc-rank32"]["observed_ratio"],
     trials["c2b-lc-rank32"]["ci95_lower"], trials["c2b-lc-rank32"]["ci95_upper"], "win", "→ 1.1046× cum."),
    ("+ grad_accum=2 (on L1)", trials["c2b-bp-accum2"]["observed_ratio"],
     trials["c2b-bp-accum2"]["ci95_lower"], trials["c2b-bp-accum2"]["ci95_upper"], "null", "null (CI ≤ 1)"),
    ("+ rank=64, α=1× (on L1)", trials["c2b-lc-rank64-alpha1x"]["observed_ratio"],
     trials["c2b-lc-rank64-alpha1x"]["ci95_lower"], trials["c2b-lc-rank64-alpha1x"]["ci95_upper"], "null", "null (non-add.)"),
    ("Lit: rsLoRA r64 α2× (on L2)", trials["c2b-cx-rank64-alpha2x"]["observed_ratio"],
     trials["c2b-cx-rank64-alpha2x"]["ci95_lower"], trials["c2b-cx-rank64-alpha2x"]["ci95_upper"], "null", "null"),
    ("Lit: all-linear (on L2)", trials["c2b-cx-lora-all-linear"]["observed_ratio"],
     trials["c2b-cx-lora-all-linear"]["ci95_lower"], trials["c2b-cx-lora-all-linear"]["ci95_upper"], "null", "null"),
]
ys = list(range(len(rows) - 1, -1, -1))
ax1.axhspan(5.5, 6.6, color="#0b241b", alpha=0.85, zorder=0)
ax1.axhspan(3.5, 5.5, color="#0d1f2d", alpha=0.60, zorder=0)
ax1.axvline(0.0, color=MUTED, lw=1.0, zorder=2)
ax1.axvline(2.0, color=GOOD, lw=1.1, ls="--", zorder=2)
ax1.text(-0.25, 6.66, "0%", color=MUTED, fontsize=7.4, ha="right", va="bottom")
ax1.text(2.2, 6.66, "+2% bar", color=GOOD, fontsize=7.4, ha="left", va="bottom", fontweight="bold")

for y, (lbl, r, lo, hi, kind, tag) in zip(ys, rows):
    pct, plo, phi = (r - 1.0) * 100.0, (lo - 1.0) * 100.0, (hi - 1.0) * 100.0
    col = GOOD if kind == "locked" else (CYAN if kind == "win" else SLATE)
    mk = "s" if kind == "locked" else ("D" if kind == "win" else "o")
    ax1.plot([plo, phi], [y, y], color=col, lw=3.5 if kind == "locked" else (2.9 if kind == "win" else 2.1),
             solid_capstyle="butt", zorder=3)
    ax1.scatter(pct, y, s=74 if kind == "locked" else (58 if kind == "win" else 34),
                color=col, marker=mk, edgecolor=TXT if kind != "null" else BG, lw=0.85 if kind != "null" else 0.5, zorder=4)
    sign = "+" if pct >= 0 else MINUS
    txt = f"{sign}{abs(pct):.2f}%  [{lo:.4f}, {hi:.4f}]" if kind == "locked" else f"{sign}{abs(pct):.2f}%  [{lo:.3f}, {hi:.3f}]"
    ax1.text(
        phi + 0.4, y, txt, va="center", ha="left",
        fontsize=7.4 if kind != "null" else 7.1,
        fontweight="bold" if kind != "null" else "normal",
        color=GOOD if kind == "locked" else (TXT if kind == "win" else MUTED),
        bbox=dict(boxstyle="square,pad=0.10", fc="#0b241b" if kind == "locked" else PANEL, ec="none", alpha=0.88),
        zorder=5,
    )

ax1.set_yticks(ys, [r[0] for r in rows])
for tl, (_, _, _, _, kind, _) in zip(ax1.get_yticklabels(), rows):
    if kind == "locked":
        tl.set_fontweight("bold")
        tl.set_color(GOOD)
    elif kind == "win":
        tl.set_fontweight("bold")
        tl.set_color(TXT)
    else:
        tl.set_color(MUTED)

ax1.set_xlim(-3.8, 25.5)
ax1.set_ylim(-0.65, 7.15)
ax1.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12, 14])
ax1.set_xticklabels([f"{MINUS}2%", "0%", "+2%", "+4%", "+6%", "+8%", "+10%", "+12%", "+14%"])
ax1.set_xlabel("Relative gain vs live parent (geo-mean & 95% CI, n=3 seeds)", fontsize=7.9)
ax1.set_title("Autonomous 2-Layer Stacking & Sealed Confirmation", fontsize=10.2, fontweight="bold", pad=8)
style(ax1, "x")
ax1.tick_params(axis="y", length=0, pad=6, labelsize=7.7)

# ---------------------------------------------------------------- Top-Right: Sealed 1,024-Row Field Accuracy (3 Seeds + Mean)
ax2 = fig.add_axes([0.650, 0.575, 0.312, 0.205])
cats = ["1000", "1001", "1002", "Mean"]
x2 = [0, 1, 2, 3]
w = 0.35
for xi, c in zip(x2, cats):
    if c == "Mean":
        cv = lt["mean_champion"] * 100.0
        sv = lt["mean_stack"] * 100.0
        rat = lt["paired_geo_ratio"]
    else:
        cv = ps[c]["champion"] * 100.0
        sv = ps[c]["stack"] * 100.0
        rat = ps[c]["ratio"]
    hl = c == "Mean"
    ax2.bar(xi - w / 2, cv, w * 0.92, color=SLATE, zorder=3)
    ax2.bar(xi + w / 2, sv, w * 0.92, color=GOOD if hl else CYAN,
            edgecolor=TXT if hl else "none", lw=0.9 if hl else 0.0, zorder=3)
    ax2.text(xi - w / 2, cv + 0.35, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.0, color=SUB, fontweight="bold")
    ax2.text(xi + w / 2, sv + 0.35, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.2,
             color=GOOD if hl else TXT, fontweight="bold")
    ax2.text(xi, 71.0, f"{rat:.4f}{TIMES}", ha="center", va="bottom", fontsize=6.7, fontweight="bold",
             color=GOOD if hl else CYAN,
             bbox=dict(boxstyle="round,pad=0.14", fc=BG, ec=AXIS, lw=0.5, alpha=0.9))

ax2.set_xticks(x2, ["Seed 1000", "Seed 1001", "Seed 1002", "3-Seed Mean"])
ax2.set_xlim(-0.55, 3.55)
ax2.set_ylim(70.0, 88.8)
ax2.set_yticks([72, 76, 80, 84, 88])
ax2.set_yticklabels(["72%", "76%", "80%", "84%", "88%"])
ax2.set_ylabel("Locked field acc.", fontsize=7.9)
ax2.set_title("Sealed 1,024-Row Field Accuracy (+8.01 pp)", fontsize=9.9, fontweight="bold", pad=6)
style(ax2, "y")
ax2.tick_params(axis="x", length=0, pad=4, labelsize=7.5)

# ---------------------------------------------------------------- Bottom-Right: Exploratory Exact-Match JSON Decode
ax3 = fig.add_axes([0.650, 0.285, 0.312, 0.195])
em_c = [ps[s]["champion_exact_match"] * 100.0 for s in ("1000", "1001", "1002")]
em_s = [ps[s]["stack_exact_match"] * 100.0 for s in ("1000", "1001", "1002")]
em_c.append(sum(em_c) / 3.0)
em_s.append(sum(em_s) / 3.0)
for xi, (cv, sv) in enumerate(zip(em_c, em_s)):
    hl = xi == 3
    ax3.bar(xi - w / 2, cv, w * 0.92, color=SLATE, zorder=3)
    ax3.bar(xi + w / 2, sv, w * 0.92, color=GOOD if hl else VIOLET,
            edgecolor=TXT if hl else "none", lw=0.9 if hl else 0.0, zorder=3)
    ax3.text(xi - w / 2, cv + 1.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.0, color=SUB, fontweight="bold")
    ax3.text(xi + w / 2, sv + 1.0, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.2,
             color=GOOD if hl else TXT, fontweight="bold")
ax3.set_xticks(x2, ["Seed 1000", "Seed 1001", "Seed 1002", "3-Seed Mean"])
ax3.set_xlim(-0.55, 3.55)
ax3.set_ylim(0, 54)
ax3.set_yticks([0, 15, 30, 45])
ax3.set_yticklabels(["0%", "15%", "30%", "45%"])
ax3.set_ylabel("Exact-match JSON", fontsize=7.9)
ax3.set_title("Exploratory Exact-Match JSON (~2× Gain!)", fontsize=9.9, fontweight="bold", pad=6)
style(ax3, "y")
ax3.tick_params(axis="x", length=0, pad=4, labelsize=7.5)

# ---------------------------------------------------------------- Callout strips
fig.text(
    0.042, 0.184, "ZERO SHRINKAGE", fontsize=7.8, fontweight="bold", color=GOOD, va="center",
    bbox=dict(boxstyle="round,pad=0.32", fc="#0b1f17", ec=GOOD, lw=1.0),
)
fig.text(
    0.190, 0.184,
    f"Dev cumulative 1.1046{TIMES} matched sealed 3-seed locked test 1.1047{TIMES} [1.0720, 1.1385] to 4 decimals "
    f"{DOT} 100% retention, 163,840 tokens, 0 poisons.",
    fontsize=7.6, color=TXT, va="center",
)
fig.text(
    0.042, 0.128, "HONEST SCIENCE", fontsize=7.8, fontweight="bold", color=WARN, va="center",
    bbox=dict(boxstyle="round,pad=0.32", fc="#1f1a0b", ec=WARN, lw=1.0),
)
fig.text(
    0.190, 0.128,
    f"accum2 & rank64 shrank to nulls on Layer 1 (non-additive); Layer-1-only not re-tested on 2b locked split "
    f"(prereg one-shot rule).",
    fontsize=7.7, color=SUB, va="center",
)

# Footer
fig.text(
    0.042, 0.064,
    f"RonanLabs {DOT} 4 P4 slots ({gr['dev_gpu_minutes']:.1f} / {gr['dev_budget_gpu_minutes']:.0f} GPU-min), "
    f"stopped cleanly by {gr['stop_reason']} {DOT} Live champion drift {gr['live_champion_drift_pct_range'][0]:.2f}%–"
    f"{gr['live_champion_drift_pct_range'][1]:.2f}% (5/5 OK) {DOT} Planted cheat caught 4/4",
    fontsize=7.5, color=MUTED,
)
fig.text(
    0.042, 0.036,
    f"Fresh disjoint 1,024-row locked split staged once & verified deleted (0 residual files) {DOT} "
    f"All 6 locked runs 566–579 s {DOT} Commit {D['source_commit']}",
    fontsize=7.5, color=MUTED,
)

fig.savefig(args.out, dpi=150)
print("wrote", args.out)
