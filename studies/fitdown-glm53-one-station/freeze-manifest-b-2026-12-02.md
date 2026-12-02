# Freeze manifest, Part B (2026-12-02 PT): hash addendum

Adds hashes only; changes no rule. Per Amendment 1, Part B is published before the first BL or RB counted unit.

- `fitdown/freeze/MANIFEST-B.json`, sha256 `3a826661cf7011edca825ebe61052021d3b754fdcdbf48aaf8ba855a1763a50f`
  (fitdown commit `77a8afa`; the manifest records the input commit `dae1412` and repeats Part A's sha256
  `82abaa4cc187cb8db977c300ee9bdfa3d5b1607eb5e4af27df85b0d350f1c14a`).

Recorded readiness results:
- RB pinned-tactic full-system smoke: speed metric 66.9 and 67.0 tok/s on two boots (BL spike value 52.1);
  24/24 identical outputs after restarting both the sidecar and the GB300 server.
- `--max-logprobs 64` smoke: 24/24 identical with and without the flag on BL and on RB.
- Energy meter: absent; energy is not measured.

Status of the R units (Part A): R1, R2 and R3 completed and valid. The logprob slice could not run on R1 (the frozen
harness parses only vLLM's token-id format for top-logprobs); its disposition is a PI decision, recorded as a dated
deviation before any slice boot.
