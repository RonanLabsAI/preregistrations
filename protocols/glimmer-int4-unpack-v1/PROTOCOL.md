# Glimmer INT4 weight unpacking on one GB300, v1

Study: `glimmer-int4-unpack-v1`, a bounded kernel generation under the approved SelfOptimize template.
Written December 22, 2026 PT, before any measurement of the candidates below.
Kernels are written by a coding agent (Claude Opus 5.6). A person approves any promotion.

## Question

Can changing how the INT4 projection kernels turn packed weights into MMA operands raise
single-request output speed by at least 5% for Muse Glimmer 1.5 30B INT4 with its INT4 DFlash-2
assistant on one DGX Station GB300?

## Why this target

Earlier public profiling put the INT4 kernels at 8.39 ms of summed device time per verification
round, out of 15.34 ms of server decode time per round. The target's packed weights are about
14 GB. Reading them once at the published HBM bandwidth would take about 2 ms. The kernels are
therefore slower than a bandwidth limit alone predicts. The working hypothesis is that per-weight
unpacking arithmetic is the main cost. Stage 0 tests that hypothesis and can refute it.

Ten earlier INT4 trials and 22 follow-up trials (December 21) are prior tuning data. This
champion was selected from them, on the same prompts used here. They are not evidence for this study.

## Champion

TensorFold at `0df3436105adacaba792b642520102afd69dd520` with the published attention, 0.70 draft
prior, round 10 and `fast` patches. Executable SHA-256
`c72d3f7e7321ddac661081d439ec2e641cd8f31a1ac5daa7fe036893902da553`; its INT4 module
`c9666601721933f5f28302c1bdbd4c24b2d9dab637d533587b73003bb14ab933`.

Models: `meta-models/Muse-Glimmer-1.5-30B-INT4` at `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` and
its `-assistant` at `1966a87abdb368b106ae19d1382667ecf6d0b928`. CUDA 13.2, driver 595.99.02.

Prior fresh starts: prose 224.5, 222.6 and 223.9 tok/s; CSV 343.6, 343.2 and 343.7 tok/s.

## Arms

Only the INT4 CUDA module changes. Planner, attention, model files, client and timing code are frozen.

**Class A, exact.** The weight reaching the MMA must be the same BF16 value as the champion's.

* `A1`: replace `(q + off) * sc` with one fused `q * sc + off * sc`. When `q + off` and `off * sc`
  are exact in FP32, both forms round the same real number once, so the result is identical.
  Expected gain is only about 3% of throughput, inferred from the earlier packed-arithmetic trial.
* Further exact variants found during Stage 1 may be added to A1.

**Class B, deferred scale.** `B1`: give the MMA the exact BF16 integers `16 + q`, accumulate one
256-weight group, then apply `acc += sc * (group_sum - (16 - off) * row_sum(x))`. This removes FP32
arithmetic and BF16 conversion from every weight. It also skips the BF16 rounding of each weight that
the checkpoint's specification defines. **It therefore changes the arithmetic, and can change tokens.**
Estimated upper bound is about 1.3x throughput if unpacking dominates.

## Stage 0: what is the limit? (diagnostic, no promotion)

Time the five projection shapes in the published kernel harness with (a) unpacking replaced by a
bit reinterpretation and (b) the MMA removed. Outputs are meaningless and are not checked. If (a)
saves less than 15% of gate/up time, the hypothesis is refuted: record that and stop Class B.

## Stage 1: kernel screens (exploratory)

At most 12 compiled variants in total. Screens select one finalist per class by the weighted sum of
median kernel times: 52 gate/up + 52 down + 52 QKVG + 52 O + 1 full vocabulary projection
(12.33 times the slice). Screens never support a speed claim about the model.

Gate for Class A finalist, all required:

* 25/25 byte-identical outputs in the published harness (1, 3, 8, 13 and 16 rows).
* Zero BF16 mismatches over every stored (scale, offset) pair in both checkpoints' language-model
  projections, times all 16 codes.
* Zero memcheck errors and zero racecheck hazards.

Gate for Class B finalist, all required:

* Zero memcheck errors and zero racecheck hazards.
* Error against an FP64 reference that uses the **BF16-rounded** weights: report it. Error against
  an FP64 reference that uses the **unrounded** weights must not exceed the champion's.
  Measured on real layer weights as relative root-mean-square error.

A finalist whose predicted weighted kernel time is not at least 2% below the champion's is not
taken to Stage 2. It is recorded as a null.

## Stage 2: paired end-to-end test (confirmatory)

For each finalist, six pairs of fresh server starts on prose and six on CSV. Order alternates
champion-candidate, candidate-champion. Each start is one warmup and five timed requests:
8,192 prompt tokens, 1,024 forced output tokens, temperature 0, concurrency 1, at least 8,190
cached tokens. Request SHA-256 must begin `9ce615977357` (prose) or `c1f21ac3307a` (CSV).

Start value: 5,120 output tokens divided by client wall seconds. Estimate: geometric mean of the
paired candidate/champion ratios. Interval: 95% t interval on the six log ratios (5 degrees of
freedom). Starts are the unit of replication, not requests.

Then the 26-task coding and review queue: three starts for the finalist and one for the champion.

**Promote** (Class A only) if prose and CSV both have a point ratio of at least 1.05 and a lower bound above
1.00, the champion's coefficient of variation is at most 1.5% on each workload, median time to
first token is at most 1.10 times the champion's, and every queue run scores 26/26.

**Real but below the bar** (Class A only) if both lower bounds exceed 1.00 and the other gates pass.
The patch is kept, with no recommendation to deploy.

**Class B cannot be promoted by this study**, whatever its speed. If it meets the same speed bar
and scores 26/26 in all three queue runs, the outcome is "advance to a separate quality study".
Twenty-six short tasks cannot establish that changed arithmetic preserves quality.

**Null** otherwise.

Secondary, descriptive only: server decode milliseconds per round, rounds, accepted drafts per
round, output fingerprints, and queue time.

## Stop rules and budget

* Three GPU-hours and one device in total. No shared route or running service is changed.
* First champion start on a workload outside 3% of the mean of its prior starts: stop and investigate.
* A failed start is repeated once and reported. Completed starts are never dropped.
* Production need for the device ends the run within 120 seconds. Completed pairs are kept.

## Limits

One GPU, one model, one request at a time and two fixed prompts that were also used for tuning.
Nothing here measures batched serving, long reviews or other hardware. The agent that writes the
kernels also runs the tests. The decision script is frozen with this file to limit that conflict.

## Outcome

Recorded in this repository whether the result is positive, null, stopped or not run.
