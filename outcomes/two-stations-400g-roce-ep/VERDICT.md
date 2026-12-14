# Verdict: Two Stations as One — 2×400G CX-8 RoCEv2 & EP Backends

**Verdict: FAIL (preregistered serving gate).** Production stays on the existing two-rail launch (`A3 / R2`); nothing promoted.

Preregistered locally; timestamps not externally verifiable. Phase 2 results commit `a350e52`; Phase 2b `tuner5` root-cause commit `3dddb6c`.

## Summary Table (2× DGX Station GB300, GLM-5.3 NVFP4, SGLang TP2+EP2, 3 Cold Boots)

| Arm | 480 KiB C8-v AR (µs) | 1.875 MiB C32-v AR (µs) | 1.875 MiB `all_gather` (µs) | Engine C8 (tok/s) | Engine C32 (tok/s) | 64K Prefill (tok/s) | Hangs / Canary |
|---|---:|---:|---:|---:|---:|---:|---|
| **R1 / A1** *(1 rail, tuner3)* | 47.5 | 91.3 | **68.9** | **464** | 1,057 | 10,892 | 0 / 3 · 8/8 × 3 |
| **R2 / A3** *(2 rails merged, tuner4 prod)* | 52.0 | 74.8 | **267.9** *(3.9× bug)* | 444 | **1,171** | **14,474** | 0 / 3 · 8/8 × 3 |
| **X1 / A6** *(2 rails nomerge + 1 QP)* | **45.2** | **70.2** | 253.0 | 443 *(FAIL)* | 979 *(−16%, FAIL)* | 13,936 *(−3.7%, FAIL)* | 0 / 3 · 8/8 × 3 |

- **Microbench vs. Engine:** `A6` won the isolated graph all-reduce microbench cleanly (`45.2` vs `47.5 µs` at C8; `70.2` vs `74.8 µs` at C32) and then failed every Stage R win and guardrail bar (`C32 −16%`, `64K prefill −3.7%`).
- **Root cause of the 3.7–3.9× `all_gather` bug (Phase 2b):** Upstream NCCL's example tuner plugin initializes `*nChannels = 1` instead of `0`, trapping uncovered collective sizes above 1 MiB on 1 channel. Fixing that single line cut `1.875–2.36 MB` all-gathers from `270–339 µs` to `59–62 µs` (`3.5–5.4×` faster; `tuner5` failed Stage M all-reduce split checks so prod stayed on `A3`).
- **First 2-Station 400G CX-8 RoCEv2 EP race (`81/81` validated, `0` hangs):** `DeepEP 2.6.0` (`125 µs` D+C, GIN GDAKI, FP8 dispatch) < `NCCL EP 0.3.1` (`204 µs`, GIN GDAKI) < `UCCL-EP` (`333 µs`, CPU proxy, bf16).
