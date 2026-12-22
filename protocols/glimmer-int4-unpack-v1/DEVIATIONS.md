# Deviations

## 1. Prompt date pinned (December 22, 2026 PT, before any candidate ran in Stage 2)

The first champion start on prose measured **202.8 tok/s**. That is 9.3% below the mean of its prior
starts (223.7), so the control-band rule stopped Stage 2. No candidate had been started.

**Cause.** The checkpoint's chat template puts `Current date: <today>` in the system prompt. The
request bytes and their SHA-256 were unchanged, but the rendered prompt was not the one used for the
December 21 starts. The model wrote different text, which needed about 323 verification rounds
per reply instead of about 295. Decode time per round was about the same (15.4 against 15.3 ms).

**Test of the cause.** One diagnostic start used the same champion executable with only the template's
`current_date` line replaced by the literal `2026-12-21`. It measured **222.4 tok/s**, and four of
its six replies had the December 21 fingerprint `3b72bd5116fd`.

**Change.** Every Stage 2 and queue start, for every arm, uses that pinned template
(SHA-256 `a8f4033f5300f257da0784fe7f06f199ac95a661415d03159850c13650817b9b`; the original is
`ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`). Stage 2 restarts from pair 1.
Kernels, finalists, order, gates, control band and `analyze.py` are unchanged.

**Kept in the record, not used in the estimate:** the 202.8 start and the 222.4 diagnostic start.
Both count toward the GPU budget.

**Consequence for reading the result.** The frozen limits say two fixed prompts. This shows how much
that matters: changing one date in the prompt moved the unchanged champion by about 9%.
A candidate that changes tokens can gain or lose speed the same way, so milliseconds per round
should be read beside tokens per second, especially for Class B.
