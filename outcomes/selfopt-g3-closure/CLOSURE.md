# SelfOptimize G3 Campaign Closure Record (2026-12-08)

This record formally closes the SelfOptimize Generation 3 campaign (`G3.0`–`G3.4`) under `fleet-protocol-v0.md` Section 13.1 (PI decision, 2026-12-08 PT).

| Generation | Outcome Record | Summary | Disposition |
|---|---|---|---|
| G3.0 | `outcomes/selfopt-g3-0/STATUS.json` | Whole-model counter replay ~485% overhead | Stopped before patching (invalid instrument) |
| G3.1 | `outcomes/selfopt-g3-1/VERDICT.md` | Device idle ~3%; EXL3 36.05% C1 / 59.09% C16 | Host/idle & guard candidates not admitted (<1.05x) |
| G3.2 | `outcomes/selfopt-g3-2/VERDICT.md` | Isolated EXL3 counters; synthetic transfer failed | Stopped; captured real served payloads |
| G3.3 | `outcomes/selfopt-g3-3/VERDICT.md` | Best kernel `1.0469x` -> `1.0164x [1.0143, 1.0185]` E2E | Occupancy arms not admitted (<1.05x) |
| G3.4 | `outcomes/selfopt-g3-4/VERDICT.md` | Best C16 stages `1.0013x [1.0009, 1.0017]`; LUT `~0.20–0.40x` | All 6 projection uppers <1.05x; campaign stopped |

**Final Campaign Status:** Closed as a receipt-gated null; champion `7c1bc0be` retained; no `G3.5` authorized. Future SelfOptimize v3 work moves to Idleworks v2 `selfoptimize-campaign` (`P4`) per `fleet-protocol-v0.md` Section 13.4 (Gate 0 headroom survey → Campaign #1 `rtx6000`).
