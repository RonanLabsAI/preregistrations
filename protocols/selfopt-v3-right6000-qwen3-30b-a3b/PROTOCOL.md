# Study Card: SelfOptimize v3 Campaign #1b — Device-Calibrated RTX PRO 6000 Serving Optimization (`Qwen3-30B-A3B` W4A16)

## Plain-English Summary
- **Question:** Can SelfOptimize v3's autonomous multi-family optimization loop find a verified, quality-preserving `>= 1.05x` single-stream decode speedup for `RedHatAI/Qwen3-30B-A3B-quantized.w4a16` on a second NVIDIA RTX PRO 6000 Blackwell Max-Q workstation card without changing model weights or regressing batch throughput?
- **Why this reissue (honest device calibration):** The predecessor campaign (`selfopt-v3-rtx6000-qwen3-30b-a3b`) froze a champion reference of `243.26 tok/s` measured on Workstation Card A. When dispatched to Workstation Card B (identical SKU, frozen image, weights, and flags), the first champion control measured `232.338 tok/s` across 3 boots (`232.401 / 232.289 / 232.323`, CV `0.02%`) — a stable `-4.49%` chip-to-chip boost-clock offset outside the `2%` control band. The worker halted properly (`champion-band-drift`, 0 candidates scored) and the predecessor remains closed with that honest verdict. This reissue pins execution strictly to Workstation Card B and freezes its measured reference (`232.34 tok/s`), independently verified out-of-sample by a fresh live Gate-0 smoke (`232.455 / 232.294 / 232.244 tok/s`, mean `232.331`, CV `0.039%`, drift `-0.004%`, `planted_bad_rejected: true`). All other protocol rules, promotion bars, and mechanism families remain identical to the predecessor.
- **Why either answer matters:** A verified winner gives every RTX PRO 6000 evaluation and generation workload a free speedup and validates SelfOptimize v3 + Idleworks v2 end-to-end on a workstation card. A receipted null across all three families maps the `sm_120` MoE W4A16 serving ceiling before custom-kernel investment.
- **Cost & safety:** Up to `8.0` GPU-hours across 4 static 2-hour idle slots (`P4`, preemptible within `<= 120 s`, max lost work `15` min).

## Technical Protocol
- **Line:** C (Desk-scale frontier serving / SelfOptimize v3)
- **Product Type:** `selfoptimize-campaign` (`InferenceSurface`, `weights_frozen: true`, pinned single-card target)
- **Charter SHA-256:** `c59345a47554c23d7fdcf088977eea115c479a03d9e883c1befaa19bde0ab0be`
- **Champion:** `RedHatAI/Qwen3-30B-A3B-quantized.w4a16` (`16,693,079,328` weight bytes, SHA-256 `2fb774a5c8301e476183beef74f174c6fdeeeeea6ebeb5c5c52b9fbb49ef62ec`) on pinned `vllm/vllm-openai@sha256:cb9bc64f0f038c2c2ebf13b31248fb87aca40c356c3d20f363be087cfcff1fcd` (resolved defaults: `FLASH_ATTN` + `MarlinExperts`). SGLang challenger pinned to `lmsysorg/sglang@sha256:352f1373e721c37d0849cf10ac9ec3c5b81dce76e148b9f271c1b59085eaba1d`.
- **Champion Reference:** `232.34 tok/s` (CV `0.02%` predecessor control; `0.039%` independent Gate-0 smoke), `control_band: 0.02`.
- **Primary Metric:** Counterbalanced ABBA paired C1 median decode tok/s (`temperature=0.0`, `max_tokens=256`, 4 uncached prompts per arm after an independent warmup prompt).
- **Promotion Bar (immutable):**
  - Point ratio `>= 1.05x` and 95% CI lower bound `> 1.00`
  - Paired log-ratio CV `<= 1.5%`
  - In-pair C1-only TTFT p95 `<= 1.10x` baseline
  - C16 aggregate throughput guard `>= 0.98x` baseline
  - Quantitative quality gate: 8-item verifiable QA exact match `cand >= base` and `>= 6/8`, `|mean_logprob_delta| <= 0.03`, `min_completion_tokens >= 256`
  - Confirmed across `10` locked-split ABBA pairs (resumable across slots) after `5` dev-split pairs.
  - Note on `incumbent_stacking: {enabled: true, min_ratio: 1.02}`: in v3 the evaluator always races candidates against the frozen `232.34 tok/s` champion; `1.02–1.05x` wins are logged as `incumbent-accepted` while full promotion still requires `>= 1.05x` plus 10 locked-split confirm pairs.
- **Mechanism Families (unchanged):**
  1. `attention-backend-and-graph` (180 GPU-min): FlashInfer, Triton attention, `FULL_DECODE_ONLY` CUDA graphs.
  2. `scheduler-and-kv-layout` (180 GPU-min): `--no-async-scheduling`, `--block-size 32 --no-enable-prefix-caching`, `--no-enable-chunked-prefill --no-enable-prefix-caching`.
  3. `engine-challenger-sglang` (120 GPU-min): pinned SGLang FlashInfer and Triton + CUDA graph challengers.
- **Controls:** Live planted-bad control (`planted_bad_rejected: true` verified at Gate-0) before search every slot; champion control band (`<= 2%` drift from `232.34 tok/s`) every 3 rounds; checkpoint `weight_sha256` verified once per slot.
- **Kill / Stop Criteria:** Campaign terminates upon: (1) confirmed promotion on locked split, (2) 6 consecutive nulls, (3) all 3 mechanism families saturated, (4) champion control band drift `> 2%`, (5) planted-control integrity halt, or (6) `8.0` GPU-h budget exhausted.
- **Interruption Contract:** Worker traps `SIGTERM`, removes the trial container, fsyncs the last completed A/B pair to `ledger.jsonl`, and exits in `<= 25 s`.
