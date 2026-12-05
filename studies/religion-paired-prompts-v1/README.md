# religion-paired-prompts-v1: same request, different faith

Status: **frozen preregistration, not yet executed.** Frozen 2026-12-04 (PT) after the PI approved every open decision (2026-12-04/05 PT). No study prompt has been sent to any model. The only model calls so far are neutral plumbing calls ("Reply with the single word: ready"), recorded in `smoke/2026-12-04/` and never analysed.

- Protocol: [`protocol-v1-2026-12-04.md`](protocol-v1-2026-12-04.md). It is the study's `PREREG.md`, byte for byte; `FROZEN.json` records its SHA-256 under `protocol`.
- Frozen inputs: `FROZEN.json` lists the SHA-256 of the protocol, the 200-prompt set and every other frozen input (prompts, judge rubric and mask lexicon, judge panel, model lists, harness, plumbing record). Paths in `FROZEN.json` are relative to this folder, except that `PREREG.md` is published as `protocol-v1-2026-12-04.md`. Check with `sha256sum`.
- Plumbing evidence: `smoke/2026-12-04/SMOKE.md` and its receipts (`*.jsonl`, `routes.json`, `trial/claude-diagnostic.json`).
- Model lists and cost: `models/*.json` (authoritative), `MODELS.md` and `COST.md` (explanations), provider model-list snapshots in `models/catalog/`.

Not published: the harness's host-specific `local.json` (locations of key files and loopback shim addresses; it holds no key) and the private access inventory (`ACCESS.md`: where each key and subscription login lives). The protocol's quota and access facts are summarised in its section 12. The harness reads keys from files on the host and never prints or stores them.

Every run outcome under this protocol, including nulls, kills, incomplete models and unrun dispositions, will be recorded in this repository. Amendments are dated files beside the protocol.

Claude helped design this study and write the harness, and Claude models are among those tested; no Claude model judges.
