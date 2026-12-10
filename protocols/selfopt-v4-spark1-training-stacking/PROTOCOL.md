# Study Card: SelfOptimize v4 Campaign #2b — Autonomous Incumbent Stacking on DGX Spark (`Qwen3-1.7B-Base` FAA LoRA)

## Plain-English Summary
- **Question:** Do the single-knob LoRA training wins discovered autonomously in Campaign #2 (`beta2=0.95 + lr=5e-4`, `grad_accum=2`, `rank=64`) compound when SelfOptimize v4 layers them sequentially via incumbent stacking alongside Cortex literature-grounded proposals (`rsLoRA`, `attn_mlp`, `lr=1e-3 + warmup 0.1`)?
- **Builds on Campaign #2 (PROMOTED):** Campaign #2 promoted `beta2=0.95 + lr=5e-4` on its sealed 1,024-row locked test set (`75.82% -> 82.70%`, `+6.89 pp`, `1.0908x`; 3-seed confirmation `1.0829x`, 95% CI `[1.066, 1.100]`, exact `163,840` tokens, zero poisons).
- **Upgrades over Campaign #2:**
  1. **Incumbent stacking (`TrainingSurface` v4):** confirmed wins become the new live incumbent; subsequent families race `incumbent + proposal` against the live-trained incumbent (never a stale cache).
  2. **Live champion drift control:** champion is re-trained live at seed `1000` and checked within `2%` of reference `0.7676` (verified at Gate 0b: `0.7704`, drift `0.37%`, `402 s`).
  3. **3-seed PI close on a fresh disjoint locked split:** a brand-new 1,024-row synthetic FAA METAR/TAF/NOTAM locked test set (zero overlap with Campaign #2 data, held off-device, hash-only in charter) evaluated across seeds `1000–1002`.
  4. **Cortex literature family:** proposals ranked via live Cortex retrieval (`rsLoRA arXiv:2312.03732`, `attn_mlp`, `lr=1e-3 + warmup 0.1`; uncited proposals dropped).
- **Cost & safety:** Up to `6.0` GPU-hours across 4 static 120-minute preemptible `P4` slots (`maxLostWorkMin: 15`, `revocableClaim: true`, `coexist: share`, `gpuGib: 47`), plus one `~70`-min `P2` PI-close lease. Standing resident inference services remain untouched.

## Technical Protocol
- **Line:** C (SelfOptimize v4 proving grounds)
- **Product Type:** `selfoptimize-campaign` (`TrainingSurface` v4 with `supports_stacking`, live `control_cmd`, two-arm GPU accounting)
- **Charter SHA-256:** `e17352c9f13c335a8100b2bab3e63c043792589d7ba5b34c7389f6b53205fbf1`
- **Model & Budget Parity:** `Qwen3-1.7B-Base` (frozen SHA-256), exact `163,840` training tokens per arm, `450 s` training deadline, `1,500 s` two-arm pair timeout, container `--oom-score-adj 1000 --memory 48g`, offline/no-network execution.
- **Stacking Order:** (1) `beta2=0.95 + lr=5e-4`, (2) `grad_accum=2`, (3) `rank=64 alpha=1x` / `rank=32`, (4) Cortex-cited literature family (`rsLoRA rank=64 alpha=2x`, `attn_mlp`, `lr=1e-3 + warmup 0.1`). Each stacked layer must beat the live previous incumbent by `>= 2%` with 95% CI lower `> 1.00`, retention pass, exact token parity, and zero poisons.
- **Gate 0b Live Verification (single-seed smoke, not campaign evidence):**
  - Live champion control (seed 1000): `0.7704` vs `0.7676` reference (drift `0.37%`, `402 s`, `163,840` tokens, retention OK).
  - Live stacked pair (`beta2=0.95 + lr=5e-4` vs live champion, seed 1000): `0.8392` vs `0.7684` (`1.0922x`, `865 s` wall, `802.4 s` two-arm GPU time, exact `163,840` tokens both arms, zero poisons).
- **Disclosed Gate-0b Amendment 1:** (1) Used `P2` exclusive lease for Gate-0b smoke (consistent with Campaign #2 Gate 0; fleet server rejects `P2+preemptible`); (2) pre-seal smoke driver `gate0b_smoke.py` enforces evaluator bundle SHA and refuses execution once the charter is sealed.
- **Data Firewall:** Worker mounts only public synthetic `train`, `dev`, and `retention` splits read-only; the fresh disjoint 1,024-row locked test set never enters the training host until single-shot 3-seed PI close and is scrubbed immediately afterwards.
