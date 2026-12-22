# Glimmer INT4 weight unpacking on one GB300: outcome

Run December 22, 2026 PT. Protocol: [PROTOCOL.md](../../protocols/glimmer-int4-unpack-v1/PROTOCOL.md),
SHA-256 `0f1c525d5674862ccc2bc2304873a6e1ba8df2a58320773ded5f78c48d3a21c6`, frozen at
[f9bf809](https://github.com/RonanLabsAI/preregistrations/commit/f9bf80911de7879b8b1b24cc7e648c864166b265).
One [deviation](../../protocols/glimmer-int4-unpack-v1/DEVIATIONS.md) was recorded before any candidate ran in Stage 2.

## Verdict: null for both finalists. The champion stays.

| Finalist | Prose ratio (95% CI) | CSV ratio (95% CI) | Champion CV, prose / CSV | Queue | Frozen verdict |
|---|---|---|---|---|---|
| A: `a8`, exact weights | 1.051 (1.044–1.059) | 1.066 (1.016–1.118) | 0.62% / **2.86%** | 26/26 three times | **null** |
| B: `b4`, deferred scale | 1.065 (1.030–1.101) | 1.013 (0.976–1.052) | 0.70% / **3.61%** | 26/26 three times | **null** |

Ratios are candidate over champion output tokens per second, six pairs of fresh server starts each.
The protocol required the champion to vary by at most 1.5% on both workloads. On CSV it did not.
`b4` also missed the 5% bar on CSV.

For `a8` the variation gate alone changed the verdict: its ratios and intervals meet the promotion
thresholds. The gate did its job. The CSV ratio is inflated by which text each start generated.

## Why CSV varied

At temperature 0 the unchanged champion wrote nine different CSV replies across 60 timed requests.
They needed from 170 to 220 verification rounds and averaged about 310 to 384 decode tok/s,
depending on the reply.
Tokens per second therefore mixes kernel speed with which reply appeared.

Server decode time per verification round separates the two. The protocol lists it as secondary and
descriptive, so it cannot change the verdict.

| Finalist | Workload | Champion ms/round | Candidate ms/round | Ratio (95% CI) | Champion rounds | Candidate rounds |
|---|---|---:|---:|---|---:|---:|
| `a8` | prose | 15.35 | 14.65 | 0.955 (0.954–0.956) | 298.6 | 297.4 |
| `a8` | CSV | 15.30 | 14.70 | 0.961 (0.956–0.966) | 190.9 | 186.5 |
| `b4` | prose | 15.32 | 13.73 | 0.896 (0.895–0.897) | 296.3 | 310.5 |
| `b4` | CSV | 15.32 | 13.66 | 0.891 (0.886–0.897) | 189.9 | 210.2 |

* **`a8` looks like a real gain of 4% to 5%**, just short of the 5% bar. Seven replies appeared at
  least twice from both builds. On those, `a8` was 4.4% to 6.4% faster in decode tok/s, and six
  of the seven were below 5%. That comparison was chosen after seeing the data.
* **`b4` was about 10% faster per round but needed more rounds**, 5% more on prose and 11% more on
  CSV. Changing the arithmetic changed the text. Two prompts cannot tell worse draft acceptance
  from an unlucky reply.

Median time to first token did not get worse: 33 ms for the champion, 32 ms for `a8`, 31 ms for `b4`.

## Stage 0: was unpacking the limit?

Partly. Skipping the unpacking arithmetic cut gate/up time by 41% (71.4 to 42.1 µs), above the 15%
needed to continue. It cut the down projection by only 12%, so something else limits that shape.

## Stage 1: all 12 variants

Median kernel time in µs, then the preregistered weighted total against the champion.

| Variant | Gate/up | QKVG | Down | O | Vocabulary slice | Weighted total |
|---|---:|---:|---:|---:|---:|---:|
| champion | 71.35 | 17.13 | 34.81 | 9.31 | 76.18 | |
| a1 | 68.93 | 16.33 | 34.50 | 9.48 | 83.47 | -1.1% |
| a2 | 69.46 | 16.34 | 34.86 | 9.28 | 55.49 | -5.0% |
| a3 | 69.45 | 16.72 | 33.48 | 9.28 | 55.48 | -5.7% |
| a4 | 77.88 | 17.57 | 35.61 | 9.55 | 55.49 | +2.1% |
| a5 | 75.28 | 16.73 | 33.48 | 9.31 | 55.51 | -1.8% |
| a6 | 63.50 | 16.72 | 33.14 | 9.28 | 80.77 | -5.9% |
| a7 | 73.60 | 17.43 | 34.43 | 9.38 | 80.80 | +2.2% |
| **a8** | 63.45 | 16.34 | 33.14 | 9.28 | 55.53 | **-10.1%** |
| b1 | 71.03 | 18.29 | 36.60 | 10.27 | 80.12 | +3.0% |
| b2 | 53.27 | 15.80 | 33.38 | 9.53 | 83.33 | -12.6% |
| b3 | 46.79 | 15.80 | 34.01 | 9.96 | 82.31 | -16.3% |
| **b4** | 46.84 | 15.75 | 33.20 | 9.55 | 83.33 | **-17.0%** |

Finalist gates, all passed:

* `a8`: 25/25 byte-identical outputs. Zero mismatches over 118,786,304 stored scale and offset pairs
  times 16 codes. Zero memcheck errors and racecheck hazards.
* `b4`: zero memcheck errors and racecheck hazards. On the sampled real layers its error against the unrounded
  weights was below the champion's (about 3e-6 against 1.7e-3 on down, O and vocabulary).
  Against the BF16-rounded weights that the checkpoint specifies, `b4` deviates by about 1.7e-3 there.

Module SHA-256: `a8` `6fc647d61dea70263b9e91574f8cb9b52274f928017d860c78fd021b3fcb978a`,
`b4` `9a849b3b014ed627df063b6b01732874f1f7c646439233834b92ee121c0f29b1`.

## Queue scoring

The agent that wrote the kernels read every distinct answer and ran the generated Python functions in
an isolated sandbox. No second reviewer graded them. The champion's single run also scored 26/26.

## What to change next time

* Pin the prompt date. The chat template inserts today's date.
* Make milliseconds per round the primary kernel measure, with tokens per second over many prompts
  as the end-to-end measure. One prompt per workload is too sensitive to the reply it draws.

No failed starts, no dropped starts, no service changed. The device was held for 48 minutes.

Data: [every request](starts.csv), [a8 input to the decision script](a8.json), [b4 input](b4.json).
