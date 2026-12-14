# Verdict: Autonomous 2-Layer LoRA Stacking on DGX Spark

**Verdict: PROMOTED.** All 4 preregistered criteria passed on a brand-new disjoint 1,024-row, 3-seed locked test (`1× DGX Spark GB10`, `Qwen/Qwen3-1.7B-Base`, FAA METAR/TAF/NOTAM text → strict JSON, fixed at `163,840` tokens / 12 steps).

Preregistered locally; timestamps not externally verifiable. Charter SHA-256: `e17352c9f13c335a8100b2bab3e63c043792589d7ba5b34c7389f6b53205fbf1`.

## Sealed 3-Seed Disjoint Locked-Test Results (`n = 1,024`)

| Seed | Champion field acc. | 2-Layer Stack (`beta2=0.95 + lr=5e-4 + rank=32`) | Delta | Ratio | Exact-Match JSON |
|---|---:|---:|---:|---:|---:|
| 1000 | 76.37% | 84.45% | +8.07 pp | 1.1057× | 21.9% → 42.8% |
| 1001 | 75.75% | 84.67% | +8.91 pp | 1.1177× | 22.0% → 43.9% |
| 1002 | 77.42% | 84.47% | +7.05 pp | 1.0910× | 23.2% → 43.3% |
| **Mean / Geo** | **76.52%** | **84.53%** | **+8.01 pp** | **1.1047×** `[1.0720, 1.1385]` | **22.4% → 43.3%** |

- **Zero dev-to-test shrinkage:** locked geo-mean ratio `1.1047×` vs dev cumulative estimate `1.1046×`.
- **Integrity:** `100%` retention (`1.0 / 1.0`), exact `163,840` training tokens, `0` poisons across all 6 locked runs (`566–579 s` wall each); locked split staged once and verified deleted (`0` residual files).
- **Honest scope caveat:** Per the preregistered one-shot single-comparison rule, Layer-1-only was not re-tested on this locked split; Layer 2's incremental `+2.07%` (CI `[1.010, 1.032]`) is measured on dev, while the full 2-layer stack (`+8.01 pp` / `1.1047×`) is sealed on the 3-seed locked test.
