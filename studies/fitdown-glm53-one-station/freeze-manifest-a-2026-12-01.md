# Freeze manifest, Part A (2026-12-01 PT): hash addendum

Adds hashes only; changes no rule. Per Amendment 1, Part A is published before R1.

- Protocol: `protocol-v1-2026-12-01.md`, sha256 `48bf924bd897dc5d64b9ba5a3d2295ca2807a1199bb213f14d946b07a2815c3f`
- Amendment 1: `amendment-1-2026-12-01.md`, sha256 `71b7619710b818bd6e7faf4bed6c0ec2f18393883531da8cd0ef9211508d3346`
- `fitdown/freeze/MANIFEST-A.json`, sha256 `82abaa4cc187cb8db977c300ee9bdfa3d5b1607eb5e4af27df85b0d350f1c14a` (fitdown commit `ae3455c`; the manifest records the input commit `7f6cf1d`)

Recorded in the manifest, by readiness result:
- R KV dtype: `fp8_e4m3`. The BF16 KV smoke failed the capacity criterion (KV pool 242,624 tokens, 267,359
  required), so FP8 is kept and the KV dtype is listed in the BL - R and RB - R confound bundles, as the protocol says.
- Checkpoint re-hash: 47 shards pass on both Stations. Post-scorer: 380 of 500 reproduced. Calibration overlap: 0.
- Predictions: the drafter's are recorded; the PI declined to predict.
