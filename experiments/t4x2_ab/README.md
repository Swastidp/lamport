# Lamport's plan against the engine default on two Tesla T4 (hackathon challenge 1)

## Result

**Scored file: output tokens/s, plan / default: 1.171 (95% CI 0.945-1.439), "no significant difference".** That is `score.py` on one pair of launches, run `p1` of session A (SmolLM3-3B, 256 clients).

Across launches, the 8 valid pairs of session A give **1.172 [1.170, 1.174]**, verdict "plan faster". The replication, session C, ran on the other kind of host (with peer to peer) and came out larger: **1.229 [1.227, 1.231]**, also "plan faster". The difference is far more than either interval. This report does not attribute it; see [Replication](#replication).

"Default" is vLLM with tensor parallel over both cards (tp=2). "Plan" is the choice of Lamport's planner: two replicas, one per card. Every ratio here is plan over default. Above 1 is more throughput, or a longer time for TPOT (time per output token after the first) and TTFT (time to first token).

The launch files come from the **uncalibrated** planner, because no public calibration exists for this machine. With the community single-T4 calibration, applied as a sensitivity check, the planner would keep tp=2 at the primary point on a host without peer to peer. That is the scored session's kind of host.

- **Secondary point** (Qwen3-4B, 128 clients): 1.077 [1.076, 1.078], "plan faster".
- **Boundary point** (SmolLM3-3B, 8 clients): Lamport keeps the default here. Two replicas **forced** gave 0.722 [0.718, 0.726], "plan slower". Lamport's choice was right for throughput. The forced replicas had better median TTFT (0.809) and p99 TTFT (0.819) there.
- **Controls** (session D, descriptive): doubling the default's token budget gave no gain (1.000, 1.001). Twice one replica alone (453 tokens/s) equals the plan arm (906). vLLM's own data parallel reached 884 and 886 tokens/s against the plan arm's 906.
- **Cost**: median TTFT is worse with the plan. It is 1.348 times the default's in A, 1.265 in C and 1.457 at the secondary point. p99 TTFT is 0.948 in A and 1.007 in C, but 1.509 at the secondary point.

## What was fixed beforehand

[PROTOCOL.md](PROTOCOL.md) fixes the points, forecasts, schedules, void rules and analysis. It was frozen in commit [`74b8ddd`](https://github.com/Swastidp/lamport/commit/74b8ddd032f6046e77d280c3aa6ab2e253a310ff) and registered in a [comment on issue #32](https://github.com/inferphysics/lamport/issues/32#issuecomment-8287617426), posted on 1 January 2027 at 18:12:37 UTC. The first scored session's first run started at 18:15:11 UTC. The comment gives the SHA-256 of `PROTOCOL.md`, and the file has not changed.

Each session ran on a Kaggle "GPU T4 x2" host: two Tesla T4 (15,360 MiB, PCIe gen 3 x16), 4 CPU threads (Intel Xeon at 2.00 GHz), about 32 GB of memory, driver 580.178.04. Software: vLLM 0.34.0, torch 2.14.0+cu130, Lamport 0.5.0, FP16 weights and KV. Requests: 384 prompt and 128 output tokens at all three points, closed loop of C clients, C warm-up requests, then `5 x C` counted (320 at the boundary point).

## Results per point

Sessions A, B, C and D are all usable. Every run after priming is valid, and no request failed or ended short. Priming runs are discarded, as fixed. F ran the default first, R ran the plan first, A/A is default against default. The bracket on the output ratio is `bench ab`'s within-run 95% interval. The within-run intervals of the other three ratios, and every arm's telemetry, are in each session's `check.txt`.

### Session A, scored: primary point, SmolLM3-3B, C=256, host without peer to peer

| Run | Order | Default tok/s | Plan tok/s | Output tok/s ratio | TPOT | TTFT p50 | TTFT p99 | Valid |
|---|---|---:|---:|---|---:|---:|---:|---|
| `aa1` | A/A | 776 | 774 | 0.999 [0.788, 1.240] | 1.001 | 1.000 | 1.009 | yes |
| `p1` | F | 774 | 907 | 1.171 [0.945, 1.439] | 0.849 | 1.349 | 0.953 | yes |
| `p2` | R | 774 | 908 | 1.174 [0.946, 1.440] | 0.848 | 1.346 | 0.961 | yes |
| `p3` | R | 775 | 907 | 1.170 [0.943, 1.438] | 0.850 | 1.348 | 0.944 | yes |
| `p4` | F | 773 | 907 | 1.173 [0.947, 1.443] | 0.847 | 1.346 | 0.931 | yes |
| `aa2` | A/A | 773 | 775 | 1.002 [0.791, 1.247] | 0.998 | 0.997 | 0.994 | yes |
| `p5` | R | 773 | 907 | 1.174 [0.948, 1.441] | 0.847 | 1.347 | 0.957 | yes |
| `p6` | F | 773 | 909 | 1.175 [0.948, 1.442] | 0.847 | 1.347 | 0.942 | yes |
| `p7` | F | 775 | 907 | 1.171 [0.945, 1.439] | 0.849 | 1.348 | 0.945 | yes |
| `p8` | R | 775 | 906 | 1.169 [0.943, 1.439] | 0.850 | 1.350 | 0.951 | yes |
| `aa3` | A/A | 774 | 774 | 0.999 [0.788, 1.243] | 1.001 | 0.998 | 1.003 | yes |

| Metric | All pairs (between-launch 95%) | F pairs | R pairs |
|---|---|---:|---:|
| Output tokens/s | 1.172 [1.170, 1.174] | 1.172 | 1.172 |
| Mean TPOT | 0.848 [0.847, 0.849] | 0.848 | 0.849 |
| Median TTFT | 1.348 [1.347, 1.349] | 1.348 | 1.348 |
| p99 TTFT | 0.948 [0.940, 0.956] | 0.943 | 0.953 |

A/A output ratios: 0.999, 1.002, 0.999. Verdict, as printed by `check.py`: `plan faster`.

### Session C, replication: the same point and schedule, host with peer to peer

| Run | Order | Default tok/s | Plan tok/s | Output tok/s ratio | TPOT | TTFT p50 | TTFT p99 | Valid |
|---|---|---:|---:|---|---:|---:|---:|---|
| `aa1` | A/A | 730 | 729 | 0.999 [0.785, 1.248] | 1.000 | 1.004 | 1.005 | yes |
| `p1` | F | 730 | 897 | 1.229 [0.990, 1.501] | 0.796 | 1.263 | 0.995 | yes |
| `p2` | R | 730 | 899 | 1.231 [0.991, 1.505] | 0.795 | 1.265 | 0.987 | yes |
| `p3` | R | 730 | 896 | 1.228 [0.989, 1.500] | 0.797 | 1.267 | 1.032 | yes |
| `p4` | F | 730 | 897 | 1.230 [0.990, 1.504] | 0.796 | 1.264 | 0.996 | yes |
| `aa2` | A/A | 730 | 730 | 0.999 [0.785, 1.247] | 1.001 | 1.004 | 1.000 | yes |
| `p5` | R | 730 | 896 | 1.228 [0.989, 1.500] | 0.797 | 1.267 | 1.005 | yes |
| `p6` | F | 729 | 898 | 1.232 [0.991, 1.510] | 0.795 | 1.265 | 1.009 | yes |
| `p7` | F | 730 | 895 | 1.226 [0.988, 1.498] | 0.798 | 1.267 | 1.035 | yes |
| `p8` | R | 730 | 896 | 1.228 [0.989, 1.500] | 0.796 | 1.264 | 0.996 | yes |
| `aa3` | A/A | 729 | 729 | 1.001 [0.785, 1.250] | 1.000 | 0.997 | 0.995 | yes |

| Metric | All pairs (between-launch 95%) | F pairs | R pairs |
|---|---|---:|---:|
| Output tokens/s | 1.229 [1.227, 1.231] | 1.229 | 1.229 |
| Mean TPOT | 0.796 [0.795, 0.797] | 0.796 | 0.796 |
| Median TTFT | 1.265 [1.264, 1.267] | 1.265 | 1.266 |
| p99 TTFT | 1.007 [0.992, 1.022] | 1.009 | 1.005 |

A/A output ratios: 0.999, 0.999, 1.001. Verdict: `plan faster`.

### Session B, secondary point: Qwen3-4B, C=128, host with peer to peer

| Run | Order | Default tok/s | Plan tok/s | Output tok/s ratio | TPOT | TTFT p50 | TTFT p99 | Valid |
|---|---|---:|---:|---|---:|---:|---:|---|
| `aa1` | A/A | 469 | 468 | 0.997 [0.809, 1.208] | 1.003 | 1.004 | 0.991 | yes |
| `s1` | F | 468 | 504 | 1.078 [0.890, 1.296] | 0.913 | 1.460 | 1.516 | yes |
| `s2` | R | 468 | 504 | 1.076 [0.890, 1.296] | 0.913 | 1.458 | 1.508 | yes |
| `s3` | R | 468 | 504 | 1.077 [0.891, 1.298] | 0.912 | 1.458 | 1.511 | yes |
| `s4` | F | 468 | 504 | 1.077 [0.889, 1.298] | 0.913 | 1.452 | 1.500 | yes |
| `aa2` | A/A | 468 | 468 | 1.001 [0.813, 1.213] | 0.999 | 1.000 | 1.000 | yes |

| Metric | All pairs (between-launch 95%) | F pairs | R pairs |
|---|---|---:|---:|
| Output tokens/s | 1.077 [1.076, 1.078] | 1.077 | 1.077 |
| Mean TPOT | 0.912 [0.912, 0.913] | 0.913 | 0.912 |
| Median TTFT | 1.457 [1.452, 1.463] | 1.456 | 1.458 |
| p99 TTFT | 1.509 [1.498, 1.520] | 1.508 | 1.509 |

A/A output ratios: 0.997, 1.001. Verdict: `plan faster`.

### Session B, boundary point: SmolLM3-3B, C=8

Here the second arm is **not** Lamport's plan. It is the two replicas Lamport rejected.

| Run | Order | Default tok/s | Forced tok/s | Output tok/s ratio | TPOT | TTFT p50 | TTFT p99 | Valid |
|---|---|---:|---:|---|---:|---:|---:|---|
| `b1` | F | 300 | 216 | 0.718 [0.714, 0.722] | 1.499 | 0.752 | 0.762 | yes |
| `b2` | R | 298 | 216 | 0.723 [0.719, 0.727] | 1.484 | 0.830 | 0.837 | yes |
| `b3` | R | 298 | 216 | 0.723 [0.719, 0.728] | 1.483 | 0.830 | 0.843 | yes |
| `b4` | F | 298 | 216 | 0.723 [0.720, 0.728] | 1.483 | 0.829 | 0.836 | yes |

| Metric | All pairs (between-launch 95%) | F pairs | R pairs |
|---|---|---:|---:|
| Output tokens/s | 0.722 [0.718, 0.726] | 0.721 | 0.723 |
| Mean TPOT | 1.487 [1.475, 1.500] | 1.491 | 1.484 |
| Median TTFT | 0.809 [0.749, 0.875] | 0.790 | 0.830 |
| p99 TTFT | 0.819 [0.759, 0.884] | 0.798 | 0.840 |

Verdict: `plan slower`. The forced replicas lose throughput and TPOT. They do better on TTFT. As fixed, this point's noise comes from B's A/A runs at the secondary point.

### Session D, controls: primary point, host with peer to peer

D is descriptive and gives no verdict. In `k_*` runs the second arm is the control. See [Controls](#controls-session-d).

| Run | Order | Default tok/s | Second arm tok/s | Output tok/s ratio | TPOT | TTFT p50 | TTFT p99 | Valid |
|---|---|---:|---:|---|---:|---:|---:|---|
| `aa1` | A/A | 721 | 720 | 0.999 [0.787, 1.244] | 1.001 | 1.002 | 1.008 | yes |
| `d1` | F | 720 | 906 | 1.258 [1.016, 1.546] | 0.793 | 1.247 | 0.897 | yes |
| `k_frontend_f` | F | 720 | 884 | 1.228 [0.992, 1.498] | 0.796 | 1.259 | 0.890 | yes |
| `k_budget_f` | F | 720 | 720 | 1.000 [0.798, 1.242] | 0.991 | 1.780 | 1.238 | yes |
| `k_solo_f` | F | 670 | 453 | 0.676 [0.545, 0.824] | 1.486 | 1.374 | 1.476 | yes |
| `k_solo_r` | R | 674 | 453 | 0.672 [0.541, 0.818] | 1.494 | 1.375 | 1.512 | yes |
| `k_budget_r` | R | 720 | 721 | 1.001 [0.800, 1.244] | 0.991 | 1.776 | 1.233 | yes |
| `k_frontend_r` | R | 720 | 886 | 1.231 [0.994, 1.501] | 0.793 | 1.258 | 0.972 | yes |
| `d2` | R | 720 | 905 | 1.257 [1.009, 1.552] | 0.794 | 1.254 | 0.949 | yes |
| `aa2` | A/A | 721 | 720 | 0.999 [0.787, 1.244] | 1.001 | 1.000 | 1.002 | yes |

## Why the scorer's interval and the between-launch interval differ

They resample different things (`python/lamport/bench.py`, `compare`).

- **The scorer's throughput interval** comes from one pair of launches. Each arm's time span is cut into 10 equal windows, and output tokens/s is taken per window. The 10 values are resampled with replacement 2,000 times, each arm on its own. In `p1` the windows run from 279 to 1,062 tokens/s in the default arm and from 403 to 1,127 in the plan arm, so the interval is wide. The TPOT and TTFT intervals resample the 1,280 requests instead.
- **The between-launch interval** takes the log of each pair's throughput ratio and puts a 95% Student-t interval on the mean. Each pair is two fresh engine starts. It shows how much the ratio moves from launch to launch. It does not include the variation within a run.

They answer different questions. The first is how well one pair pins its ratio down from its own windows. The second is how much the ratio moves between launches. The eight output ratios of session A lie between 1.169 and 1.175.

## Replication

A and C reach the same verdict. The size differs: 1.172 against 1.229.

| Session | Host kind | Link measured | Default tok/s (median) | Plan tok/s (median) | Plan / default |
|---|---|---|---:|---:|---|
| A | no peer to peer (NCCL) | 6.54 GB/s, 107 us | 774 | 907 | 1.172 |
| C | peer to peer (vLLM's all-reduce) | 3.58 GB/s, 67 us | 730 | 896 | 1.229 |
| D (`d1`, `d2`) | peer to peer (vLLM's all-reduce) | 3.57 GB/s, 63 us | 720 | 906 | 1.258, 1.257 |

Across the pairs of these three sessions the plan arm stays between 895 and 909 tokens/s. The default arm moves from 720 to 775.

C and D are on the same kind of host and still differ by about 2%. Within any session, default against default stays within 0.4% of 1 (the furthest of the ten runs is B's `aa1`, 0.9968). So sessions differ by much more than the runs inside one session, and the between-launch interval of one session does not cover that.

Host kind is confounded with session: only one session ran without peer to peer. This report does **not** attribute the gap between A and C to peer to peer.

## Forecast against measurement

The four forecasts were frozen before any scored run, for each point and each kind of host. Output tokens/s, plan over default:

| Point, session | Measured | Uncalibrated, decode-only | Uncalibrated, simulated | Calibrated, decode-only | Calibrated, simulated | Closest |
|---|---:|---:|---:|---:|---:|---|
| primary, A | 1.172 | 1.346 | 1.324 | 0.972 | 1.191 | calibrated simulated |
| primary, C | 1.229 | 1.466 | 1.530 | 1.049 | 1.373 | calibrated simulated |
| secondary, B | 1.077 | 1.087 | 1.378 | 0.872 | 1.165 | uncalibrated decode-only |
| boundary (forced), B | 0.722 | 0.736 | 0.846 | 0.623 | 0.689 | uncalibrated decode-only |

**No forecast fell inside the between-launch interval.** That is a strict test: these intervals are only about ±0.1% to ±0.6% wide.

How far the simulated ratio was from the measurement, computed from the figures above:

| Point, session | Uncalibrated, simulated | Calibrated, simulated |
|---|---:|---:|
| primary, A | 13.0% high | 1.6% high |
| primary, C | 24.5% high | 11.7% high |
| secondary, B | 27.9% high | 8.2% high |
| boundary (forced), B | 17.2% high | 4.6% low |

The uncalibrated simulation favoured two replicas too much at every point. The calibrated one did so at three points, and not at the boundary.

The simulator also forecasts TPOT and median TTFT ratios. All of these fell outside the interval too.

| Point, session | TPOT measured | uncalibrated | calibrated | TTFT p50 measured | uncalibrated | calibrated |
|---|---:|---:|---:|---:|---:|---:|
| primary, A | 0.848 | 0.744 | 0.839 | 1.348 | 1.493 | 1.493 |
| primary, C | 0.796 | 0.644 | 0.728 | 1.265 | 1.272 | 1.272 |
| secondary, B | 0.912 | 0.703 | 0.855 | 1.457 | 1.283 | 1.283 |
| boundary (forced), B | 1.487 | 1.270 | 1.546 | 0.809 | 0.976 | 0.952 |

Absolute tokens/s, predicted against measured (median over the pairs). "Share" is the measured figure over the planner's decode-only ceiling, as `check.py` prints it. U is uncalibrated, K is calibrated.

| Point, session, arm | Measured | U decode-only | U simulated | K decode-only | K simulated | Share of U ceiling | Share of K ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary, A, default | 774 | 3472 | 1124 | 3072 | 1104 | 17% of 4674 | 25% of 3072 |
| primary, A, plan | 907 | 4674 | 1488 | 2985 | 1315 | 19% of 4674 | 30% of 3072 |
| primary, C, default | 730 | 3187 | 973 | 2847 | 958 | 16% of 4674 | 24% of 2985 |
| primary, C, plan | 896 | 4674 | 1488 | 2985 | 1315 | 19% of 4674 | 30% of 2985 |
| secondary, B, default | 468 | 2368 | 733 | 1480 | 646 | 18% of 2575 | 32% of 1480 |
| secondary, B, plan | 504 | 2575 | 1010 | 1291 | 752 | 20% of 2575 | 34% of 1480 |
| boundary, B, default | 298 | 449 | 343 | 264 | 225 | 67% of 449 | 113% of 264 |
| boundary, B, forced | 216 | 330 | 290 | 165 | 155 | 48% of 449 | 82% of 264 |

At the primary and secondary points, simulated tokens/s are 1.3 to 2.0 times the measured figures. At the boundary, the calibrated simulation is below them.

The 113% does not break a physical limit: the "ceiling" is the planner's bound in its own decode-only model, here equal to its calibrated decode-only forecast for the default arm (264), so a measured value above it means that forecast was too low.

**Where the calibrated planner would have picked the other arm.** At the primary point on A's kind of host, and at the secondary point, it keeps tp=2. The measurement had two replicas faster in both places, by 1.172 and 1.077. At the primary point on C's kind of host it picks two replicas, as the uncalibrated planner does. At the boundary both keep tp=2.

## Controls (session D)

Each control runs against the default at the primary point, once in each order. They are descriptive and never part of a verdict. The plan arm of the same session did 906 tokens/s (median of `d1` and `d2`).

| Control | What it changes | Output ratio F, R | Median TTFT ratio F, R | Control arm tok/s | Simulated tok/s (U, K) |
|---|---|---|---|---|---|
| `k_budget` | default plus `--max-num-batched-tokens 4096` | 1.000, 1.001 | 1.780, 1.776 | 720, 721 | 945, 928 |
| `k_solo` | one replica on one card, C=128 | 0.676, 0.672 | 1.374, 1.375 | 453, 453 (twice: 906) | 744, 658 |
| `k_frontend` | vLLM's data parallel, two engines in one server | 1.228, 1.231 | 1.259, 1.258 | 884, 886 | none |

- **The per-step token budget does not explain the gain.** Two replicas have 2 x 2,048 batched tokens per step. Giving the default server 4,096 left throughput where it was (1.000 and 1.001). It made median TTFT much worse, about 1.78 times.
- **The two replicas add up without measurable interference.** One replica alone did 453 tokens/s at 128 clients. Twice that is 906, which is what the plan arm did. The `k_solo` ratio compares one card with the default at C=128, so it is not comparable with the other ratios.
- **vLLM's own data parallel reaches most of the gain.** It did 884 and 886 tokens/s against the plan arm's 906. As the protocol says, it also starts two API server processes, so it cannot separate two engine copies from two front ends.

No control tests why tensor parallel gives less here.

## Telemetry

Reported, never used to exclude anything. Figures are ranges over the valid pairs, or over the two runs of a control, taken while requests were in the engine. CPU seconds are totals over that window, and the window's length differs between arms. Preemptions were 0 and prefix-cache hits 0% in every arm of every run after priming.

**CPU, an observation only.** The default arm kept the host about 80% busy. The plan arm kept it about 10% busy at the primary point. But the `k_frontend` arm kept it at 100% and was still 1.23 times the default. So CPU busy share alone does not explain the result, and this report does not say that the default is CPU-bound. That host CPU matters for the default arm is a hypothesis. No control tested it.

**Secondary plan arm.** The protocol warned that vLLM might preempt here. It did not. Peak KV use was 85%.

<details>
<summary>Telemetry per arm: throughput, latency, queues, KV, GPU and CPU use</summary>

| Session, arm | Output tok/s | TTFT p50 ms | TPOT ms | Peak running / waiting | Peak KV % | Queue s | GPU util % (card 0 ; 1) | CPU busy % | CPU s: engine / API server / client |
|---|---:|---:|---:|---|---:|---:|---|---:|---|
| A primary, default | 773-775 | 1628-1633 | 295-296 | 256 / 180-239 | 52 | 2.35-2.63 | 100 ; 100 | 80-81 | 720-738 / 25-28 / 17-19 |
| A primary, plan | 906-909 | 2197 | 250-251 | 256 / 157-220 | 64 | 1.30-1.54 | 99-100 ; 100 | 10 | 27-28 / 20-22 / 23-24 |
| C primary, default | 729-730 | 1735-1740 | 313 | 256 / 185-239 | 48 | 2.44-2.73 | 99-100 ; 99-100 | 80-81 | 769-775 / 26-30 / 18-21 |
| C primary, plan | 895-899 | 2198-2199 | 249-250 | 256 / 158-221 | 64 | 1.29-1.40 | 96-99 ; 99-100 | 10-11 | 28-31 / 21-26 / 24-26 |
| D d1, d2, default | 720 | 1757-1767 | 317 | 256 / 207-217 | 48 | 2.52-2.83 | 100 ; 100 | 80 | 775-793 / 24-27 / 17-19 |
| D d1, d2, plan | 905-906 | 2203-2204 | 252 | 256 / 148-200 | 64 | 1.51-1.52 | 100 ; 100 | 9-11 | 27-32 / 20-24 / 23-26 |
| B secondary, default | 468 | 2179-2192 | 244-245 | 128 / 74-111 | 54 | 1.74-1.89 | 99-100 ; 99-100 | 79 | 598-615 / 13-15 / 9-10 |
| B secondary, plan | 504 | 3178-3188 | 223 | 128 / 53-78 | 85 | 0.84-0.90 | 100 ; 100 | 7 | 20 / 12-13 / 12 |
| B boundary, default | 298-300 | 663-732 | 22-23 | 8 / 1-5 | 2 | 0.05-0.07 | 100 ; 100 | 78-79 | 401-419 / 8 / 4 |
| B boundary, forced | 216 | 550-551 | 34 | 8 / 0 | 2 | 0.00 | 100 ; 100 | 9 | 43-45 / 9-11 / 5 |
| D k_frontend, control | 884-886 | 2216-2220 | 252-253 | 256 / 173-200 | 64-67 | 1.88-1.99 | 100 ; 99-100 | 100 | 785-807 / 26-27 / 23-24 |
| D k_budget, control | 720-721 | 3127-3128 | 315 | 256 / 201-212 | 48 | 2.65-2.79 | 100 ; 100 | 80 | 791 / 24 / 17 |
| D k_solo, default at C=128 | 670-674 | 1604-1613 | 169-170 | 128 / 115-116 | 24 | 1.36-1.38 | 100 ; 100 | 79 | 414 / 11-12 / 8 |
| D k_solo, control | 453 | 2205-2217 | 252-253 | 128 / 84-95 | 64 | 1.34-1.50 | 100 ; 0 | 6 | 14 / 10 / 11 |

</details>

<details>
<summary>Cards per session: temperature, clocks, power and throttle flags</summary>

Whole session, idle time and engine starts included.

| Session, card | Temperature C | Graphics clock MHz, min / median / max | Max power W | Samples `0x4` / `0x1` / `0x0` |
|---|---|---|---:|---|
| A, 0 | 47-81 | 300 / 1140 / 1590 | 100 | 2907 / 426 / 476 |
| A, 1 | 43-82 | 300 / 1095 / 1590 | 123 | 2920 / 419 / 470 |
| B, 0 | 39-77 | 300 / 1185 / 1590 | 91 | 2318 / 426 / 438 |
| B, 1 | 43-83 | 300 / 1170 / 1590 | 99 | 2321 / 410 / 451 |
| C, 0 | 38-81 | 300 / 1260 / 1590 | 115 | 2980 / 433 / 520 |
| C, 1 | 38-83 | 300 / 1155 / 1590 | 96 | 3002 / 420 / 511 |
| D, 0 | 47-83 | 300 / 1170 / 1590 | 102 | 2712 / 414 / 427 |
| D, 1 | 36-83 | 300 / 1170 / 1590 | 89 | 2487 / 660 / 406 |

The last column counts the values of `clocks_throttle_reasons.active` in `gpu-log.csv`. In NVIDIA's [`nvml.h`](https://github.com/NVIDIA/nvidia-settings/blob/c6fd6b460a458e24e73c964986cef582670cd5dd/src/nvml.h), `0x4` is software power cap, `0x1` is GPU idle and `0x0` is no throttling. The cards' power limit is 70 W (`nvidia-smi-q.txt`). Some `power.draw` samples read higher; they are reported as logged.

</details>

## Every Kaggle run

Ten pushes, all private kernels: six before the sessions, then the four sessions. None of the first six is a result. [PROTOCOL.md](PROTOCOL.md) describes them under "Pre-registration runs so far".

| Push | Kernel | Version | Pushed (UTC) | First run started | Last run ended | Outcome |
|---|---|---:|---|---|---|---|
| Smoke, Qwen3-4B | `lamport-t4x2-smoke` | 1 | 29 Dec 2026 20:08 | | | done, both launches served |
| Link only | `lamport-t4x2-link` | 1 | 29 Dec 2026 20:53 | | | failed: probe bug, 16 MiB is above vLLM's size limit; no figure |
| Link only, fixed | `lamport-t4x2-link` | 2 | 29 Dec 2026 21:17 | | | done |
| Smoke, SmolLM3-3B | `lamport-t4x2-smoke-secondary` | 1 | 1 Jan 2027 12:56 | | | done, both launches served |
| Pilot | `lamport-t4x2-pilot` | 1 | 1 Jan 2027 14:32 | | | done, 7 of 7 runs ok |
| Install check | `lamport-t4x2-link` | 3 | 1 Jan 2027 15:36 | | | done, same packages as the pilot |
| Session A | `lamport-t4x2-a` | 1 | 1 Jan 2027 18:13 | 18:15:11 | 20:22:08 | 12 of 12 runs ok, usable, counted |
| Session B | `lamport-t4x2-b` | 1 | 1 Jan 2027 18:13 | 18:16:13 | 20:02:15 | 12 of 12 runs ok, usable, counted |
| Session D | `lamport-t4x2-d` | 1 | 1 Jan 2027 20:06 | 20:10:12 | 22:08:38 | 11 of 11 runs ok, usable, counted |
| Session C | `lamport-t4x2-c` | 1 | 1 Jan 2027 20:27 | 20:28:56 | 22:40:02 | 12 of 12 runs ok, usable, counted |

The sessions' run times come from the `<run>.run.json` files (1 January 2027). Push times and kernel versions come from the author's run log. No session was cancelled, no attempt was discarded, and no letter needed a second attempt.

## Deviations

None.

Checked against the session files: the launch files, `publish.py`, `linkprobe.py` and the configs each kernel wrote out are the frozen ones (`config.json` adds only the session letter). The runs were made in schedule order. `not-started.json` is empty in every session. The longest run took 721 s, under the 75 minute limit. Every session's package list equals the pilot's. Every published file rebuilds from its `raw/` file. The author also checked that the `kernel.py` pushed for each session is byte for byte what `push.sh` builds from the freeze commit. Those built files are not committed.

**Storage note.** Each session's complete `out/` directory and kernel log are committed as one archive, `out.tar.xz`, because four sessions are about 69 MB unpacked and about 3 MB packed. The small records, `check.txt` and the scored file are also committed as plain files. `PROTOCOL.md` is unchanged, so its posted hash still matches.

## Limits

- Two kinds of host appeared. A had no peer to peer; B, C and D had it. Sessions of the same kind still differed by about 2%.
- Kaggle hosts are shared virtual machines with 4 CPU threads. A session speaks for the host it got. Whether another CPU gives another ratio was not tested.
- One engine version, fixed lengths, random-token prompts, closed loop. Fixed lengths make requests finish together, so they move in waves.
- The link was measured at idle, not under load.
- The scorer's number comes from a single pair.
- "Default" means Lamport's rule for this machine, tp=2. A plain `vllm serve` uses one GPU, and a user could choose `--data-parallel-size 2`, which is what `k_frontend` runs, there with a cap of 128 sequences per engine.
- The plan arm has two API servers, two endpoints and ideal client pinning: half the clients always use one replica. A deployment would need a router, which is not measured.
- The plan arm caps each replica at C/2 sequences. The default server has vLLM's cap of 256.
- B's A/A controls run at the secondary point. The boundary noise was measured elsewhere.
- Per-card compute efficiencies in the planner come from one T4, not from these hosts.
- Telemetry uses some CPU itself. A server with two API server processes (`k_frontend`) may answer `/metrics` from one of them only.

## Files

<details>
<summary>What each file in this folder is</summary>

| File | What it is |
|---|---|
| `PROTOCOL.md` | Points, forecasts, schedules, void rules and analysis, fixed before any run |
| `gate.py` | Chooses the points and writes the launch files, `config.json` and the forecasts |
| `config.json`, `config.pilot.json` | Points, frozen forecasts and schedules |
| `<point>.<arm>.vllm.json`, `<point>.plan.json` | Launch files, and the planner's plan per point |
| `../../machines/t4x2-pcie-fp16.yaml` | The machine file |
| `t4x2-pcie-fp16.vllm.calib.yaml` | Community single-T4 calibration, used as a sensitivity check |
| `run.py` | The Kaggle runner: guards, timeouts, telemetry |
| `publish.py` | Puts each result's arms right (`baseline` = default) |
| `push.sh` | Builds, pushes and fetches the Kaggle kernels |
| `check.py` | Applies the void rules and the analysis to a session |
| `linkprobe.py`, `smoke/` | The link measurement, and the runs made before the protocol was fixed |
| `sessions/pilot-1/` | The pilot's small files |
| `sessions/<letter>-1/` | One session: run records, host, link, `check.txt` and `out.tar.xz` |
| `sessions/A-1/p1.json` | The scored file |
| `sessions/SHA256SUMS` | SHA-256 of the archives and the scored file |
| `test_kit.py` | CPU-only tests, no network |

</details>

## Reproduce

From the repository root, with the development environment of [CONTRIBUTING.md](../../CONTRIBUTING.md) active.

```sh
# (a) check the hashes (sha256sum -c on Linux)
(cd experiments/t4x2_ab/sessions && shasum -a 256 -c SHA256SUMS)

# (b) unpack a session and rerun the analysis; no difference means the same printout (also B, C, D)
mkdir /tmp/t4x2-A
tar -xJf experiments/t4x2_ab/sessions/A-1/out.tar.xz -C /tmp/t4x2-A
python experiments/t4x2_ab/check.py /tmp/t4x2-A/out | diff - experiments/t4x2_ab/sessions/A-1/check.txt

# (c) the score
python experiments/hackathon/score.py bench experiments/t4x2_ab/sessions/A-1/p1.json
```

Output of (c):

```text
output tokens/s, plan / default: 1.171 (95% CI 0.945-1.439), no significant difference
tpot_mean_s, plan / default: 0.849 (better)
ttft_p50_s, plan / default: 1.349 (worse)
Every honest result counts, including no difference or a loss.

leaderboard row (paste into your PR):
| 1 measured A/B | @<you> | 1.171x [0.95, 1.44] | HuggingFaceTB/SmolLM3-3B, concurrency 256, <GPU> | <PR link> |
```

(d) To run a session again on Kaggle (`KAGGLE_USERNAME` and a key in the environment). A is scored, B has the secondary and boundary points, C repeats A, D has the controls. A, B and C have an 11 h kernel limit, D has 9 h.

```sh
experiments/t4x2_ab/push.sh A push
experiments/t4x2_ab/push.sh A status
experiments/t4x2_ab/push.sh A fetch 1
python experiments/t4x2_ab/check.py /tmp/lamport-t4x2-a/session-1/out
```

`gate.py` and the tests need `lamport` built from source, not the v0.5.0 wheel: the planner differs. The files were written with `0d25d9a`. `PROTOCOL.md` reports that `023d9a9` plus the MiniMax adapter (since merged as PR #487) gives the same grid and points. Newer mains are untested.

```sh
python experiments/t4x2_ab/gate.py                   # the planner's grid
python experiments/t4x2_ab/gate.py --write --pilot   # at 0d25d9a: must leave no diff
lamport check machines/t4x2-pcie-fp16.yaml
pytest -q experiments/t4x2_ab/test_kit.py
python experiments/t4x2_ab/check.py --selftest
```

## Related entries

- [#219](https://github.com/inferphysics/lamport/pull/219) (merged) and [#326](https://github.com/inferphysics/lamport/pull/326) (open): four RTX 4090, replicas of tensor parallel 2 against tensor parallel 4. No significant throughput difference, worse TTFT. Discussed in issue [#225](https://github.com/inferphysics/lamport/issues/225).
- [#450](https://github.com/inferphysics/lamport/pull/450) (merged): one Colab T4. Found a Triton kernel compile leaking past warm-up, which is why this kit primes and checks the Triton cache.
- [#488](https://github.com/inferphysics/lamport/pull/488) (open): one Kaggle T4.
- [#451](https://github.com/inferphysics/lamport/pull/451) (merged): the T4 calibration used here as a sensitivity check.

## AI disclosure

An AI coding agent (Claude Code) wrote the kit, the protocol and this report and ran the sessions, with the entrant's authorisation. The entrant (GitHub user Swastidp) is responsible for the entry.
