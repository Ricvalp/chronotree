# Workstation latency diagnostic — 3 December 2026

This estimates the cost of 10 FM integration steps over a roughly 65-second
history. It is **not a closed-loop task evaluation, a measurement of the actual
trained router, or an uncontended maximum-frequency benchmark**.

The workstation has an RTX 5000 Ada Generation with 32 GB. Another training
process was present throughout. The available local checkpoints are the 120k
teacher and S_STD at 100k (whose encoders came from the 140k teacher). Their
architectural shapes match. The selected 140k teacher and production utility
router weights were not available locally.

## Workload

- 16 predicted targets; 10 Hz target and observation cadence.
- Eight targets executed between replans: 0.8 seconds nominally.
- 32 historical leaves per retained frame; 128-token compact history budget.
- No initial conditioning video. The final history contains 648 frames and
  20,736 leaves. FULL has 20,770 decoder-context tokens; the compact policy has
  162, including current, goal, and clock tokens.
- The history contents and geometry are synthetic. Timestamps remain causal,
  and both compact readers are checked for exact, nonoverlapping leaf coverage.
- TREE and FLAT use the production utility packet controller with an initialized
  architecture-matched scorer. This is a timing proxy, not learned selection.
- Shared preprocessing and incremental encoding are measured independently using
  genuine VideoUnmask front/wrist RGBD and the frozen CLIP pipeline.
- Decoder/read adapter use BF16; router and frozen encoders use FP32. Two CPU
  threads; CPU-resident archive. No model or production inference code changed.

At each sampled history length, one warmup precedes three synchronized timing
repeats. Medians are interpolated onto 82 replans at 0, 0.8, …, 64.8 seconds.
Reported average frequency is `1 / mean(latency)`, not `mean(1 / latency)`.

## Conditional estimates from the relatively consistent loaded sweep

These include independently measured shared perception/update cost, routing,
context construction/transfers, decoding, and archive storage accounting. They
exclude model loading, simulator physics/rendering, and execution of motion.

| Method | Average latency | Final latency | Average replans/s | Final replans/s |
|---|---:|---:|---:|---:|
| Full-history teacher | 4.64 s | 8.92 s | 0.22 | 0.11 |
| Student + TREE proxy | 1.16 s | 1.57 s | 0.86 | 0.64 |
| Student + FLAT proxy | 1.42 s | 2.10 s | 0.71 | 0.48 |

**Do not use the ratio in this table as a paper efficiency claim.** At the same
40-second history in another sweep, FULL transfer/adapter time changed from
5.052 s to 0.511 s between repeats. Both student adapters changed similarly,
while CPU archive accounting stayed stable. The faster teacher endpoint was
about 1.60 s including the same shared-perception estimate, or 0.62 replans/s.
This is consistent with external GPU scheduling/copy contention; its exact cause
was not established. The mixed-regime sweep is retained, but its episode average
is not interpreted as a scaling curve or hardware limit.

The action decoder itself is much faster:

| Method | Average 10-step decoder | Final decoder | Decoder-only reciprocal average/final |
|---|---:|---:|---:|
| Teacher | 38 ms | 73 ms | 26 / 14 Hz |
| Compact TREE | 19.5 ms | 20.5 ms | 51 / 49 Hz |

These decoder-only rates exclude the observations and routing needed to produce
the context. They are not robot control rates. The learned targets remain at
10 Hz, with native 20 Hz control. Eight executed targets require 1.25 new chunks
per second to sustain the nominal schedule. The present serial pipeline does not
meet that rate throughout this diagnostic.

Shared perception contributes about 0.663 s per eight-target replan: eight raw
RGBD/CLIP/center-selection operations plus an incremental eight-frame history
update and current encoding. This composite estimate uses a short real-frame
window; later binary-counter merges are not included in that window. Long-archive
scans are included in routing/storage timings.

FULL's main bottleneck is one-record-at-a-time metadata construction and blocking
CPU-to-GPU transfers. The decoder has linear cross-attention in historical token
count and recomputes context K/V for each FM step. The current utility router
rebuilds its CPU archive index and repeatedly scores packet proposals, so its
total latency also grows with history. Bounded decoder context does not imply
constant total inference cost.

A fair optimized comparison needs bulk record transfers for FULL and a persistent
incremental archive index for the router, followed by matched measurements with
the actual selected weights on an otherwise idle GPU. These optimizations were
not implemented as part of this measurement request.

## Reproducible artifacts

- [Structural benchmark](../scripts/benchmark_replanning.py)
- [Real-frame perception benchmark](../scripts/benchmark_online_perception.py)
- [Report/plot generator](../scripts/report_replanning_benchmark.py)
- Local generated report and PNG/PDF/SVG plots:
  `runs/inspection/latency_estimate_20261203/report/`
- Main data: `structural_repeat/results.json` and `perception_repeat.json` beneath
  that inspection root.
- Variable-timing repeat: `structural_corrected/results.json`.
- Preliminary `structural/` data are superseded: that preliminary diagnostic
  did not update current-token timestamps with each sampled history length and
  omitted storage instrumentation. It is not the source of the main table.

Run the two measurement commands sequentially to avoid competing GPU processes:

```bash
uv run python scripts/benchmark_replanning.py \
  --teacher runs/inspection/eval_teacher_20261110T182813Z/frozen_10hz/checkpoint.pt \
  --student runs/inspection/eval_students_20261113T094753Z/s_std/checkpoint.pt \
  --output runs/inspection/latency_new/structural

uv run python scripts/benchmark_online_perception.py \
  --checkpoint runs/inspection/eval_students_20261113T094753Z/s_std/checkpoint.pt \
  --device cuda:0 --execute-targets 8 --warmup 2 --repeats 10 --threads 2 \
  --output runs/inspection/latency_new/perception.json

uv run python scripts/report_replanning_benchmark.py \
  --benchmark runs/inspection/latency_new/structural/results.json \
  --perception runs/inspection/latency_new/perception.json \
  --output runs/inspection/latency_new/report
```

Verification: actual-device doctor passed FP32/BF16/FP16 checks; real-frame
perception helper passed CPU and CUDA execution; synthetic utility-routing
invariants passed (`uv run pytest -q tests/test_utility_routing.py`: 9 tests).
The diagnostic changes neither checkpoints nor model architecture.

## Direct 120-second follow-up

The follow-up measures histories out to **120 seconds**, rather than extrapolating
the 65-second data. It uses 13 measured history lengths, one warmup and three
timed repetitions per method/length. History lengths are shuffled independently
within each round; methods are interleaved. Archive snapshots preserve each
shorter causal prefix. The episode-average estimate interpolates the measured
profile onto 150 replans at 0–119.2 seconds; the 120-second endpoint is measured
separately.

The endpoint has **1,200 historical frames, 38,400 leaves, and 38,434 FULL context
tokens**, versus 162 compact context tokens. This remains a synthetic-history
timing diagnostic with proxy router weights, not a continuous simulation rollout.
Shared perception is remeasured on real RGBD frames and contributes 0.690 s per
eight-target replan to the composite estimate.

| Method | Average latency | 120-second latency | Average replans/s | Endpoint replans/s |
|---|---:|---:|---:|---:|
| Teacher | 11.77 s | 22.28 s | 0.085 | 0.045 |
| Student + TREE proxy | 1.62 s | 2.50 s | 0.619 | 0.401 |
| Student + FLAT proxy | 2.18 s | 3.60 s | 0.460 | 0.278 |

The endpoint repeat ranges, including the same mean perception cost, were
16.67–23.59 s for FULL, 2.495–2.533 s for TREE, and 3.574–3.654 s for FLAT. These
are observed ranges across three repeats, not confidence intervals. The GPU had
no other compute process during the initial availability check, but another
training process started before the actual benchmark. Both saved process listings
show it. The numbers therefore **do not establish an uncontended hardware limit**.

The decoder alone took **57.6 ms on average and 107.3 ms at the endpoint** for
FULL, versus **19.5 ms average and 19.1 ms at the endpoint** for the TREE student.
The teacher's endpoint adapter/transfer time was about 21.38 s; the TREE router
took about 1.60 s, and the FLAT router about 2.71 s. Component medians need not sum
exactly to the median total. This confirms that context/transfer and routing
implementation costs dominate the complete path; a decoder-only timing ratio
cannot be substituted for a complete-policy speedup.

Artifacts:

- `runs/inspection/latency_120s_20261203/structural/results.json`
- `runs/inspection/latency_120s_20261203/structural/samples.jsonl`
- `runs/inspection/latency_120s_20261203/perception.json`
- `runs/inspection/latency_120s_20261203/gpu_telemetry.csv`
- [Generated report](../runs/inspection/latency_120s_20261203/report/report.md)
- [Latency plot](../runs/inspection/latency_120s_20261203/report/latency.png)

The report includes the exact reproduction commands. To repeat the structural
sweep, use the earlier checkpoint arguments with:

```bash
--seconds 0,0.8,1.6,3.2,8,24,40,56,72,88,104,112,120 \
--flow-steps 10 --repeats 3 --warmups 1 --order shuffled \
--output runs/inspection/latency_120s_new/structural
```
