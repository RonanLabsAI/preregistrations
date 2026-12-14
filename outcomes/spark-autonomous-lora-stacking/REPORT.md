# Report: Autonomous 2-Layer LoRA Stacking on DGX Spark

**Date:** 2026-12-10 PT  
**Hardware:** `1× NVIDIA DGX Spark (GB10)`  
**Base Model & Task:** `Qwen/Qwen3-1.7B-Base`, translating raw FAA METAR, TAF, and NOTAM weather reports into strict JSON (`163,840` training tokens, 12 optimizer steps).  
**Preregistration:** Preregistered locally; timestamps not externally verifiable (`charter_sha256: e17352c9f13c335a8100b2bab3e63c043792589d7ba5b34c7389f6b53205fbf1`).

## Summary

An autonomous multi-layer LoRA optimization loop ran 4 preemptible slots overnight (`215.22 / 360` GPU-minutes, `0` poisons) with live baselines, live champion drift controls (`0.08%–0.49%` across 5 checks vs `2%` limit), and planted budget-cheat controls (`4/4` caught). It promoted two stacked layers (`beta2=0.95 + lr=5e-4`, then `rank=32`) while rejecting two non-additive knobs (`grad_accum=2`, `rank=64`) and two literature-guided follow-ups (`rsLoRA`, `lora-all-linear`), then stopped automatically once all search families saturated.

On a brand-new disjoint 1,024-row, 3-seed locked test (`56.85` GPU-min), the 2-layer stack beat the baseline champion on every seed (`76.52% → 84.53%`, `+8.01 pp`, paired geo-mean `1.1047×`, 95% CI `[1.0720, 1.1385]`), matching the `1.1046×` dev estimate to four decimal places, while exploratory exact-match JSON decode nearly doubled (`22.4% → 43.3%`).

## Autonomous Dev Stacking Ledger (6 Trials, `0` Poisons)

| # | Family | Trial (vs live parent) | Geo Ratio | 95% CI | Disposition |
|---|---|---|---:|---|---|
| 1 | optimizer-schedule | `beta2=0.95 + lr=5e-4` (vs live champion) | **1.0822×** | [1.059, 1.106] | **Promoted (Layer 1)** |
| 2 | batching-packing | `+ grad_accum=2` (vs Layer 1) | 1.0250× | [0.988, 1.063] | Null (non-additive) |
| 3 | lora-capacity | `+ rank=64, alpha=1×` (vs Layer 1) | 1.0185× | [1.000, 1.038] | Null (non-additive) |
| 4 | lora-capacity | `+ rank=32` (vs Layer 1) | **1.0207×** | [1.010, 1.032] | **Promoted (Layer 2 → 1.1046× cum.)** |
| 5 | literature-guided | `rsLoRA rank=64, alpha=2×` (vs Layer 2) | 0.9992× | [0.994, 1.005] | Null |
| 6 | literature-guided | `lora-all-linear` (vs Layer 2) | 0.9963× | [0.977, 1.016] | Null (saturated) |

## Non-Additive Science & Caveats

- **Non-additive interactions:** Both `grad_accum=2` (`+6.32%` standalone previously → `+2.50%` null on Layer 1) and `rank=64` (`+5.17%` standalone → `+1.85%` null on Layer 1) shrank once `beta2=0.95 + lr=5e-4` was active.
- **Single-comparison rule:** Per the frozen one-shot locked-test protocol, only the final 2-layer stack was scored on the disjoint locked split. Layer 2's incremental `+2.07%` is established on dev; the full 2-layer stack (`+8.01 pp` / `1.1047×`) is sealed on the 3-seed locked test.

## Verification

Every number above is stored in [`receipt.json`](receipt.json) and asserted by [`plot.py`](plot.py). Checksums are recorded in [`SHA256SUMS`](SHA256SUMS).
