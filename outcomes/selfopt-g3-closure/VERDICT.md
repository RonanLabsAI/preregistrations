# TensorFold G3 Formal Campaign Closure (G3.0–G3.4)

Decision date: 2026-12-08 (PT)  
Authority: PI (Stephen Ronan, MD), protocol `fleet-protocol-v0.md` Section 13.1.

## Verdict

Campaign G3 (`selfopt-g3-0` through `selfopt-g3-4`, TensorFold `7c1bc0be` on GB300 `sm_103`) is **formally closed as a receipt-gated null**. Frozen champion `7c1bc0be` is retained. **No `G3.5` generation is authorized** without a separate preregistered bottleneck proof.

## Key Receipted Numbers

- **G3.0 (`selfopt-g3-0`):** Whole-model counter replay added ~485% native overhead and invoked memory backup; stopped before patching because distorted counters cannot set a speed bound.
- **G3.1 (`selfopt-g3-1`):** Valid low-overhead timelines measured EXL3 at `36.05%` C1 / `59.09%` C16, dense BF16 at `31.73%` C1 / `7.64%` C16, and device idle at `~3%`. Deleting idle time capped below the frozen `1.05x` admission bar; host-readback and absent guard changes were not admitted.
- **G3.2 (`selfopt-g3-2`):** Isolated grouped kernels showed `11–24%` achieved occupancy, `11–22%` HBM peak, 128 registers, and 32,832 shared bytes; synthetic routing transfer failed, motivating real served payload capture.
- **G3.3 (`selfopt-g3-3`):** Real 288-expert per-slot captured replay passed native transfer checks. Three occupancy arms passed 5/5 bitwise repeats; best full-EXL3 kernel arm (`C1 t4r96`) achieved `1.046897 [1.040771, 1.053060]`, projecting via conditional Amdahl to only **`1.016413 [1.014324, 1.018500]`** whole-model (below `1.05x`, not admitted).
- **G3.4 (`selfopt-g3-4`):** Best applicable C16 stages projection was **`1.001320 [1.000939, 1.001702]`** (n=10 paired blocks); C1 stages was `0.998064 [0.991337, 1.004757]`. MCG scalar lookup passed 5/5 bitwise repeats but projected `~0.395x` C1 / `~0.201x` C16. All six projection interval uppers were below `1.05x`; zero end-to-end candidate runs were admitted.

## Scope Distinction

- **Ruled out within measured scopes:** Idle-gap deletion, tested occupancy caps/tiles, additional within-step slot rebatching on the captured middle envelope, the tested MCG scalar lookup decoder, and the tested paired rotation/slot epilogue edits.
- **Not an audited whole-model null for unrun classes:** Unrun dispositions (alternative in-register decoder redesign, alternative quantization formats, C1 dense BF16) remain separate future studies requiring their own preregistrations.
- **Publication approval:** Approved for website notebook entry and short X thread once committed here; no public post or submission is authorized by this record alone (`POLICY.md`).
