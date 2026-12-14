# Report: Two Stations as One — 2×400G CX-8 RoCEv2 & EP Backends

**Date:** 2026-12-10 PT  
**Hardware:** `2× NVIDIA DGX Station GB300` (1 GB300 per Station) linked over `2× 400 Gb/s CX-8 RoCEv2` (4X NDR, MTU 9000, PFC priority 3, NCCL 2.30.7 / 2.32.7).  
**Preregistration:** Preregistered locally; timestamps not externally verifiable (`a350e52`, Phase 2b `3dddb6c`).

## 1. When the Microbench Wins and the Full Engine Says No

Linking two desk GB300 Stations with two 400G RoCEv2 cables boosts 32-user serving (`+10.8%`) and 64K prefill (`+32.9%`) on GLM-5.3 NVFP4 (`SGLang TP2+EP2`, MTP NEXTN 4/5), but introduces a slight 8-user dip (`444` vs `464` tok/s on 1 rail).

In Stage M (3 counterbalanced rounds, CUDA-graph all-reduce, `0` correctness failures), un-merging NCCL's virtual NIC with 1 QP (`A6`) beat both 1-rail (`A1`) at C8-verify (`45.2` vs `47.5 µs`) and 2-rail production (`A3`) at C32-verify (`70.2` vs `74.8 µs`). Yet in Stage R (9 cold boots, Latin-square order, `0` hangs, `8/8` canary across all 3 boots), `A6` left C8 flat (`443` vs `464`) while dropping C32 by `16%` (`1,171 → 979 tok/s`) and 64K prefill by `3.7%` (`14,474 → 13,936 tok/s`).

Gate 0b also measured C1 communication share at `26.1%` (`157` verify all-reduces = `5.33 ms` of a `20.4 ms` MTP cycle), proving a `10%` C1 latency win requires a `≥38%` per-all-reduce cut — far beyond any NCCL env flag.

## 2. Hidden 3.7–3.9× `all_gather` Bug & 1-Line Root Cause (Phase 2b)

Inspecting Stage M's `all_gather` table revealed that production `tuner4` ran `1.875 MiB` graph `all_gather` at **`251–268 µs`** (`A3`: `267.9 µs`) vs **`68.9–75.0 µs`** on `tuner3` and stock NCCL — right across the `155 KB–5 MB` logits all-gathers emitted every decode step.

Phase 2b traced the bug to a single line in NVIDIA's upstream NCCL example tuner plugin (`plugins/tuner/example/plugin.c:362`), which initializes `*nChannels = 1` instead of `0`. Any collective size without a matching CSV row silently falls back to 1 channel (`PAT/SIMPLE/1ch`). Setting `*nChannels = 0` and adding explicit 8-channel rows cut C1-verify logits all-gather from **`216.5 → 61.0 µs`** and `1.875–2.36 MB` all-gathers from **`270–339 → 59–62 µs`** (**`3.5–5.4×` faster**). Because `tuner5`'s all-reduce split regressed `1–2 MiB` all-reduce by `5–15%`, it failed Stage M and was not promoted.

## 3. First 2-Station 400G CX-8 RoCEv2 EP All-to-All Race (`81/81` Validated, `0` Hangs)

GLM-5.3 MoE shape (`hidden=6144`, top-8 of 256 experts, 128 local experts/rank; 3 fresh-process runs per cell across 1 and 2 rails):

| Backend | Transport | 40 tok/rank D+C (µs) | 160 tok/rank Dispatch (GB/s) | Validated | Timing / Dtype Scope |
|---|---|---:|---:|---:|---|
| **DeepEP 2.6.0** | GIN GDAKI Data Direct | **125.0** (`48.4` + `76.5`) | 31 | 27/27 | Kineto kernel time, FP8 dispatch (half dispatch bytes) |
| **NCCL EP 0.3.1** *(NCCL 2.32.7)* | GIN GDAKI Data Direct | **204.4** (`86.4` + `115.5`) | **31.2** | 27/27 | Host-observed CUDA-graph p50 (kernel `80.1 + 111.1 µs`) |
| **UCCL-EP** | CPU proxy (libibverbs DMA-BUF) | **333.2** (`143.2` + `208.7`) | **14.9** | 27/27 | Bench `avg_t`, bf16, no Data Direct |

- A second 400G rail did not lower decode EP latency (latency-bound).
- **Three 1-GPU-per-node datacenter assumptions exposed:**
  1. DeepEP GIN `all_reduce` `BucketBuffer` asserts `NVLink bandwidth > 0` (crashed 18/18 runs).
  2. DeepEP LL dispatch/combine required `--num-sms 32 --allow-hybrid-mode 0` for 1-GPU/node at 128 local experts/rank.
  3. SGLang blocked both `--moe-a2a-backend deepep` (`NotImplementedError` under `FLASHINFER_TRTLLM`) and `deepep_v2` (`GlmMoeDsaForCausalLM` not registered).

## Verification

Every number above is stored in [`receipt.json`](receipt.json) and asserted by [`plot.py`](plot.py). Checksums are recorded in [`SHA256SUMS`](SHA256SUMS).
