# Study Card: SelfOptimize v3 Campaign #1 — RTX PRO 6000 Serving Optimization (`Qwen3-30B-A3B` W4A16)

## Plain-English Summary
- **Question:** Can SelfOptimize v3's autonomous multi-family optimization loop find a verified, quality-preserving `>= 1.05x` single-stream decode speedup for `RedHatAI/Qwen3-30B-A3B-quantized.w4a16` on an RTX PRO 6000 Blackwell workstation card without changing model weights or regressing batch throughput?
- **Why this model (Gate 0 & A/A proof):** We measured the RTX PRO 6000 memory bandwidth ceiling (`1,639.19 GB/s` STREAM Read, `1,496.35 GB/s` Triad). Dense `Qwen3-8B` BF16 already hits `90.4%` of STREAM Read on untuned vLLM (`9.6%` headroom) and was **rejected at Gate 0** before spending campaign compute. By contrast, `Qwen3-30B-A3B` W4A16 (MoE, 8/128 experts active, `~2.05 GB/tok` active reads) decodes at `243.26 tok/s` (`CV 0.02%`, A/A ratios `1.0005x` and `0.9987x`, C1 TTFT p95 `0.0157–0.0179 s`), using `30.4%` of STREAM Read (`69.6%` byte-roofline headroom; launch/latency bound at `4.1 ms/step`, while C16 sits at `88.8%` of DRAM bandwidth).
- **Why either answer matters:** If a serving configuration or engine challenger (FlashInfer, Triton attention, full CUDA graphs, scheduler/KV layout, or pinned SGLang) clears `>= 1.05x` on the locked confirmation split while preserving answer quality and C16 batch throughput (`>= 0.98x`), every RTX PRO 6000 eval and generation workload runs faster for free and validates SelfOptimize v3 end-to-end. If all three mechanism families saturate below `1.05x`, we get a receipted `sm_120` MoE W4A16 serving map before spending engineering hours on custom kernels.
- **Cost & safety:** Up to `8.0` graphics hours across 4 static 2-hour idle slots (`P4`, preemptible within `<= 120 s`; verified live at `1.11 s` and `1.82 s`). Never touches production routers or daily models.

## Technical Protocol
- **Line:** C (Desk-scale frontier serving / SelfOptimize v3)
- **Product Type:** `selfoptimize-campaign` (`InferenceSurface`, `weights_frozen: true`)
- **Champion:** `RedHatAI/Qwen3-30B-A3B-quantized.w4a16` (`16,693,079,328` weight bytes, SHA-256 `2fb774a5c8301e476183beef74f174c6fdeeeeea6ebeb5c5c52b9fbb49ef62ec`) on pinned `vllm/vllm-openai@sha256:cb9bc64f0f038c2c2ebf13b31248fb87aca40c356c3d20f363be087cfcff1fcd` (resolved defaults: `FLASH_ATTN` + `MarlinExperts`). SGLang challenger pinned to `lmsysorg/sglang@sha256:352f1373e721c37d0849cf10ac9ec3c5b81dce76e148b9f271c1b59085eaba1d`.
- **Primary Metric:** Counterbalanced ABBA paired C1 median decode tok/s (`temperature=0.0`, `max_tokens=256`, 4 uncached prompts per arm after an independent warmup prompt).
- **Promotion Bar (immutable):**
  - Point ratio `>= 1.05x` and 95% CI lower bound `> 1.00`
  - Paired log-ratio CV `<= 1.5%`
  - In-pair C1-only TTFT p95 `<= 1.10x` baseline
  - C16 aggregate throughput guard `>= 0.98x` baseline
  - Quantitative quality gate (required because live A/A proved `MarlinExperts` split-K reductions are non-bitwise-deterministic across identical boots): 8-item verifiable QA exact match `cand >= base` and `>= 6/8`, `|mean_logprob_delta| <= 0.03`, and `min_completion_tokens >= 256`
  - Confirmed across `10` locked-split ABBA pairs (resumable across slots) after `5` dev-split pairs.
- **Controls:** Live planted-bad control (verified on hardware before launch: `planted_bad_rejected: true`, `verdict: failed-token-gate`) executed before search; champion control band (`<= 2%` drift from `243.26 tok/s`) re-checked every 3 rounds; checkpoint `weight_sha256` verified once per slot.
- **Kill / Stop Criteria:** Campaign terminates immediately and invokes Mission Control `complete-campaign` (skipping remaining slots without mutating `units[]`) upon: (1) confirmed promotion on locked split, (2) 6 consecutive nulls, (3) all 3 mechanism families saturated, (4) champion control band drift `> 2%`, (5) planted-control integrity halt, or (6) `8.0` GPU-h budget exhausted.
- **Interruption Contract:** Worker traps `SIGTERM`, removes `$IDLEWORKS_CONTAINER` (required env; fails closed if unset), fsyncs the last completed A/B pair to `ledger.jsonl`, writes `slot-interrupted-<slot>.json`, and exits in `<= 25 s`.
