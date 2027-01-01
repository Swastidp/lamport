# Protocol: Lamport's plan against the engine default on two Tesla T4 (Kaggle)

Hackathon challenge 1. Fixed before any scored run. Prepared with AI assistance.

**The freeze** is the git commit named in the registration comment on issue #32. It pins every file
of the kit. This file's SHA-256 is also posted, for convenience. Results are added later
under `sessions/` and in `README.md`. Any other change to a kit file is listed under Deviations, with
the reason.

## Question

On one Kaggle host with two T4, does vLLM launched from Lamport's plan produce more output tokens
per second than vLLM with tensor parallel over both cards (`lamport bench ab`'s default), on the
same requests?

A second question: where Lamport keeps the default, what would the option it rejected have done?

## Setup

| Item | Value |
|---|---|
| Hardware | Kaggle "GPU T4 x2" |
| Engine | vLLM 0.34.0, the version Lamport's `vllm@0.34.0` profile is verified against |
| Formats | FP16 weights and KV (`--dtype float16 --kv-cache-dtype float16`), no BF16 on T4 |
| Machine file | `machines/t4x2-pcie-fp16.yaml`. The link is measured: 3.57 GB/s and 61 us (`smoke/link.json`) |
| Planner | main at `0d25d9a`, run beforehand. Launch files are committed. Kaggle never replans. Lamport built from main at `023d9a9` plus the MiniMax adapter, since merged as PR #487, gives the same grid and the same points, with and without the calibration |
| Benchmark | `lamport bench ab` from the v0.5.0 Linux wheel |
| Models | Revisions as in `models/README.md` |

Why the wheel: Kaggle only runs `bench ab` and `serve`. Those are Python files that do not differ
between v0.5.0 and `0d25d9a`, so nothing is compiled there. The planner does differ (the Rust cost
model), so plans are made from main and shipped as files.

## Choosing the points

`gate.py` chooses them by rule, from the planner with the measured link. No timing is used.

1. Two models: `qwen3-4b` and `smollm3-3b`. Both are pinned, ungated, attention-only and small
   enough for one card, so two replicas are possible.
2. Grid: concurrency 1 to 256, context 512 to 32768, powers of two.
3. For each model, take the cell where the plan is not tp=2 with the largest predicted tokens/s
   gain. The model with the larger gain gives the **primary** point. The other gives the
   **secondary** point. A model with no such cell would run at concurrency 256, context 512, as
   "the plan is the default".
4. **Boundary** point: the primary's model at context 512. Among the power-of-two concurrencies of
   8 or more where the planner keeps tp=2, take the one where forcing two replicas is predicted to
   cost the most.

| Point | Model | C | Context | Arm "baseline" | Arm "plan" |
|---|---|---|---|---|---|
| primary | SmolLM3-3B | 256 | 512 | default, tp=2 | two replicas, `--max-num-seqs 128` each |
| secondary | Qwen3-4B | 128 | 512 | default, tp=2 | two replicas, `--max-num-seqs 64` each |
| boundary | SmolLM3-3B | 8 | 512 | default, tp=2 | two replicas **forced**, `--max-num-seqs 4` each |

**Why SmolLM3 is primary.** It carries the largest claim. It is also where the uncalibrated and the
calibrated planner disagree about it: 1.47 against 1.05, both decode-only.

**The boundary point.** Here the planner's choice is the default split. Its own launch file also
sets `--max-num-seqs 8`, which cannot bind with 8 clients. The "plan" arm in these result files is
not Lamport's plan. It is the two replicas Lamport rejected (`boundary.forced.vllm.json`). The ratio
shows what that option would have done. The point is small: 8 clients, 320 counted requests per arm.

Requests: fixed lengths. Prompt = 3/4 of the context, output = 1/4. Closed loop of C clients, where
C is the run's concurrency, and `C` warm-up requests first. Counted after those: `5 x C`, the tool's
default, at the primary and secondary points and in the controls. `max(5 x C, 320)`, so 320, at the
boundary point. The pilot counts `2 x C`. `--max-model-len` = context in both arms.

## Forecasts

`gate.py --write` puts these in `config.json` before any run. They are given for both kinds of host,
for both planners, and for both arms.

1. **Decode-only.** The planner's own objective: tokens/s of one decode step at a full batch. It
   has no prefill in it.
2. **Simulated.** `lamport.simulate` with a closed loop of C clients, the same request counts and
   lengths, and warm-up dropped. One instance per replica, with `max_batch` = its `--max-num-seqs`
   (256 if unset) and a budget of 2,048 tokens per step. This includes prefill, as the benchmark
   does. It follows the method shown in issue #225.
3. **Ceiling.** The planner's `provenance.bound` for the step, as tokens/s. It is the bound for the
   split the planner chose at that point, and it is shown beside both arms. `check.py` reports the
   share of it that each arm reached.

So the planner's objective and the benchmark do not measure the same thing. The first is decode
only. The second includes prefill. Both forecasts are shown beside every measurement.

Output tokens/s, plan over default (TPOT and TTFT forecasts are in `config.json`):

| Point | Host | Uncalibrated, decode-only | Uncalibrated, simulated | Calibrated, decode-only | Calibrated, simulated |
|---|---|---|---|---|---|
| primary | peer to peer | 1.47 | 1.53 | 1.05 | 1.37 |
| primary | no peer to peer | 1.35 | 1.32 | 0.97 | 1.19 |
| secondary | peer to peer | 1.09 | 1.38 | 0.87 | 1.16 |
| secondary | no peer to peer | 1.03 | 1.21 | 0.84 | 1.04 |
| boundary (forced over default) | peer to peer | 0.74 | 0.85 | 0.62 | 0.69 |
| boundary (forced over default) | no peer to peer | 0.85 | 0.91 | 0.68 | 0.72 |

The simulator does not model: vLLM's preemption or its KV accounting (it uses Lamport's), two
engines slowing each other through the host, or front-end processes. Its routing is least loaded,
not the benchmark's fixed pinning. Controls `k_budget` and `k_solo` have a simulated forecast.
`k_frontend` has none, because the simulator has no notion of front ends.

**Calibration.** No public calibration exists for this machine. As a sensitivity check only, the
community single-T4 calibration from PR #451 (used in PR #450) is applied. It was fitted on one
card, on vLLM 0.36.0. `t4x2-pcie-fp16.vllm.calib.yaml` is a copy with only `machine` renamed:

```sh
sed 's/"machine": "t4-fp16-1"/"machine": "t4x2-pcie-fp16"/' \
  experiments/t4_colab_ab/t4-fp16-1.vllm.calib.yaml \
  > experiments/t4x2_ab/t4x2-pcie-fp16.vllm.calib.yaml
```

With it, the planner chooses tp=2 at every grid cell of both models except `smollm3-3b` at 256 and
512, where it predicts 1.05. So the predicted gains rest mostly on the planner being uncalibrated.

### Two kinds of host

Kaggle's T4 x2 hosts are not all alike. On some the cards reach each other directly (peer to peer)
and vLLM uses its own all-reduce. On others they cannot, and vLLM falls back to NCCL. Nobody can
choose the kind. Both were measured before any scored run:

| Host | Collective | Link |
|---|---|---|
| peer to peer, the machine file | vLLM's own | 3.57 GB/s, 61 us |
| no peer to peer (`smoke/link-no-p2p.json`) | NCCL | 6.55 GB/s, 103 us |

The uncalibrated planner chooses the same split for both, which `gate.py --write` asserts. So the
same launch files and schedules are used on either kind. **A session is never stopped, repeated or
dropped for its host.** Every session measures its link first and `check.py` prints it.

`check.py` takes the kind of host from what vLLM did: the all-reduce backends line in a default-arm
engine log. With `CUSTOM` in it the host is peer to peer. With `PYNCCL` only it is not. If no log
has the line, `link.json` decides. `check.py` prints which of the two it used, and takes the
forecasts for that kind of host.

## Controls

Descriptive. Never part of a verdict. Each is run against the default at the primary point, in
session D.

| Control | Launch | What it is for |
|---|---|---|
| `k_frontend` | one server, `--tensor-parallel-size 1 --data-parallel-size 2 --max-num-seqs 128` | vLLM's own data parallel: one endpoint, vLLM routes between two engines |
| `k_budget` | the default plus `--max-num-batched-tokens 4096` | gives one server the per-step token budget that two replicas have together |
| `k_solo` | one replica on one card, `--max-num-seqs 128`, run at C=128 | twice its tokens/s is what two replicas give with no interference |

**A limit of `k_frontend`.** It was meant to separate "two engine copies" from "two front-end
processes". It cannot. vLLM 0.34.0 starts as many API server processes as the data parallel size by
default (`vllm/entrypoints/cli/serve.py`), so this server also has two. The flag that would change
it, `--api-server-count`, is not on `lamport serve`'s allow list, and it was not worked around. The
control still separates one endpoint with vLLM's routing from two endpoints with fixed pinning.

In the `k_solo` runs both arms run at C=128, the default too. So their ratio is not comparable with
the other ratios. Read the control arm's tokens/s.

## Sessions and schedules

Each row is one session. A session is a list of `lamport bench ab` runs, and each run starts the
engine fresh for each arm. F launches the default first. R passes the launch files the other way
round, so the plan runs first. A/A is default against default: at the primary point in A, C and D, at
the secondary point in B. Each session is self-contained, with its own A/A controls. Run `i` of a
schedule, counting from 0, uses seed `20270101 + i`. Both arms of a run share it. A run is limited
to 75 minutes or the kernel time left, whichever is less.

| Session | Kernel timeout | Runs, in order |
|---|---|---|
| **A**, scored | 11 h | prime primary, `aa1`, `p1`..`p4` (F R R F), `aa2`, `p5`..`p8` (R F F R), `aa3` |
| **B**, secondary and boundary | 11 h | prime secondary, prime boundary, `aa1`, `s1`..`s4` (F R R F), `b1`..`b4` (F R R F), `aa2` |
| **C**, replication | 11 h | session A's schedule again, same seeds. Fixed in advance |
| **D**, controls | 9 h | prime primary, `aa1`, `d1` (plan against default, F), `k_frontend` F, `k_budget` F, `k_solo` F, `k_solo` R, `k_budget` R, `k_frontend` R, `d2` (plan against default, R), `aa2` |
| pilot | 1.5 h | Qwen3-0.6B-Base, in no scored point: priming, `aa1`, `f1`, `r1`, each control once, at C=256, context 512, `2 x C` counted |

### Expected length

Estimates, not limits.

The simulator is optimistic in absolute tokens/s. For the pilot's point, its uncalibrated peer to
peer forecast (`gate.simulated` on the pilot's launch files) is 2,722 tokens/s for the default arm
and 4,297 for the plan arm. The pilot measured 958 and 1,165: 0.35 and 0.27 of the forecast. The
slow end below uses 0.27 rounded down to a quarter.

The estimates assume:

- each engine start takes 90 to 150 s, as the 3B and 4B models did in the smoke runs (the pilot's
  0.6B model took about 55 s);
- each arm's throughput is between a quarter of its simulated tokens/s and its simulated tokens/s
  (the fastest of the four simulated figures for the short end, a quarter of the slowest for the
  long end);
- about 10 minutes of setup per session.

| Session | Expected length | Kernel timeout |
|---|---|---|
| A, and C | 1.9 to 6.1 h | 11 h |
| B | 1.6 to 6.0 h | 11 h |
| D | 1.7 to 5.5 h | 9 h |

At the slow end every session fits, and the longest run, priming at the boundary point, takes about 36 of
its 75 minutes. The deadline rule: the runner starts no further run when the kernel time left, less 5
minutes kept back for saving, is under 1.3 times the longest run so far or under 5 minutes.

### Rules for sessions

- Each schedule is its own Kaggle kernel: A, B, C, D. Sessions of different letters may run at the
  same time. C is pushed only after A's counted session exists.
- We never cancel a session. Every push is listed in the report with its kernel version and outcome.
  Every attempt's data is committed and reported.
- A session is complete if every scheduled run has a final record (`<run>.run.json`), priming and
  void runs included. Runs are never merged across sessions.
- A session is usable if it is complete and has enough valid runs for what it is for. Validity comes
  from the void rules only, never from a ratio.
  - A and C: at least 2 valid A/A, and at least 6 valid primary pairs with at least 3 in each order.
  - B: both A/A valid, and at least 3 valid pairs with both orders present at the secondary point and
    at the boundary point.
  - D: at least 1 valid A/A, at least one of `d1` and `d2` valid, and at least one valid run of each
    control.
- For each letter, attempts are made one at a time. The counted session is the first usable attempt.
  A further attempt is made only if the previous one was not usable. At most 3 attempts per letter.
  If none is usable the report says so and still shows every attempt.
- A's attempts never count for C, and C's never for A.
- The scored file is the first valid F pair of the primary point in A's counted session. If A has no
  usable session, it is the first valid F pair of the primary point in the earliest A attempt that
  has one, reported as coming from an unusable session. If there is none, the entry reports no score.

## Warm-up

`bench ab` does not count the first C requests. PR #450 found a one-time Triton kernel compile on
T4 leaking past that. Its slow first tokens were in the first counted wave of its second launch.
Hence the priming runs, which fill Triton's on-disk cache. The runner records every kernel added to
that cache during each later run.

vLLM's `Triton kernel JIT compilation during inference` line cannot be used to detect this. A smoke
run showed it in every fresh engine, and vLLM 0.34.0 raises it from a Triton hook that also fires
when the kernel is loaded from disk. Its presence is reported, not used to void.

In the pilot, priming added kernels to the Triton cache and no later run added any, controls
included.

## What the runner does

- **Install.** The same for every session and for the link measurement: `uv` installs vLLM and the
  Lamport wheel with `--exclude-newer 2027-01-01T14:30:00Z`, just before the pilot installed, so
  every session resolves what the pilot could. `check.py` prints whether the session's package list
  (`host.json`) equals the pilot's (`sessions/pilot-1/host.json`), and lists any differences.
- **Timeout.** A run is limited to 75 minutes or the kernel time left, whichever is less. At the
  limit its whole process group is killed. Either way it is recorded as failed by timeout, with which
  limit applied, and is void under rule 10.
- **Deadline.** It stops starting runs when the remaining kernel time is too short, and exits
  cleanly so Kaggle saves the output. Runs not started are listed in `not-started.json`.
- **Machine guard.** Before every run both cards must hold under 500 MiB and no engine process may
  be alive. If not, it cleans up and waits up to 60 s. If still not clean, it does not measure. The
  run is recorded as failed with the reason.
- **Host.** `host.json` records CPU count, `lscpu`, the cgroup CPU quota, memory, free disk, kernel
  and the installed packages.
- **Telemetry**, reported and never used to exclude: `gpu-log.csv` (2 s), `cpu-log.csv` (2 s, total
  busy share and CPU seconds per process group), `metrics-log.csv` (5 s, each replica's `/metrics`).
- The Triton cache record, per run.

## Result files

- `raw/<run>.json` is `bench ab`'s output, untouched. Its arm names, and the engine logs' names,
  follow launch order: in `raw/`, "baseline" means the arm that ran first.
- `<run>.json` is the published file. `baseline` is always the engine default. For R runs the arms
  are swapped back and the comparison is recomputed with `lamport.bench.compare`. F runs are copied
  unchanged.
- `orders.json` records the launch order of every run.
- Committed sessions go under `sessions/`. The kit's `.gitignore` keeps their engine logs.

## Void rules

A run after priming is void if any of these holds, and for no other reason. `check.py` applies
exactly this list:

1. It has no readable result file with a throughput ratio: the engine did not start or died, or
   `bench ab` failed.
2. A request failed or ended short (`comparison.warnings` is not empty).
3. An arm's recorded launch arguments or replica count are not those of the file it should have run.
4. An arm's counted requests are not the schedule's (see "Requests").
5. An arm ran a different workload: its concurrency, seed or model is not the schedule's.
6. An arm does not have one engine log per replica.
7. There is no record of the Triton cache for the run.
8. A new kernel appeared in the Triton cache during the run.
9. The machine guard failed before the run.
10. The run hit the timeout.

**A slow arm is never void, and nothing is dropped for its ratio.** A void run is not re-run on its
own. Its ratios are printed, marked void, and left out of the pooled figures.

## Analysis

Fixed, and computed by `check.py` from the published files:

- Per run: the plan over default ratio with `bench ab`'s within-run 95% interval, for output
  tokens/s, mean TPOT, median and p99 TTFT. Void reasons.
- Per arm: absolute tokens/s, peak running and waiting requests, preemptions, peak KV use,
  prefix-cache hit share, queue time, GPU utilisation, CPU busy share and CPU seconds per process
  group. Telemetry is taken over the samples where requests were in the engine.
- Per point: the geometric mean of the valid pairs' ratios, with a 95% Student-t interval on the
  log ratios. This interval is between launches, which the within-run bootstrap does not see.
- The geometric mean of F and of R separately, and every A/A ratio.
- The forecasts for the session's kind of host beside each measured ratio, whether each lies inside
  the interval, predicted against measured tokens/s per arm, and the share of the ceiling reached.
- **Usable.** `check.py` prints "usable: yes", or "usable: no" with the reasons, by the thresholds
  under "Rules for sessions".
- **Verdict** per point, only for a usable session. Otherwise "no verdict", with the reasons. Session
  D and the pilot give no verdict.
- "plan faster" or "plan slower" only if the 95% interval excludes 1 **and** the difference is larger
  than the noise, on the log scale: the size of the log of the geometric mean must exceed the largest
  size of a valid A/A log ratio. Otherwise "no difference shown".
- The scored file is chosen as under "Rules for sessions", whatever it shows. `check.py` prints the
  scorer's output for a session A's first valid F pair of the primary point. One pair carries no
  between-launch error.
- Controls: ratios against the default. Each control arm's tokens/s (twice it for `k_solo`) is set
  beside the plan arm's in `d1` and `d2`, from the same session and so the same host. If neither
  `d1` nor `d2` is valid, `--plan-from` takes the plan arm from another session, and says so.
- Any causal reading is called a hypothesis unless a control tested it.

## Known asymmetries between the arms

- **Per-step token budget.** vLLM 0.34.0 gives each server 2,048 batched tokens per step on a T4.
  Two replicas get 2 x 2,048. `k_budget` tests this.
- **Two front ends.** The plan arm has two API servers and two endpoints.
- **Ideal client pinning.** Half the clients always use one replica, half the other. A deployment
  would need a router, which is not measured.
- **`--max-num-seqs`.** The plan arm caps each replica at C/2. The default server has vLLM's cap of
  256.

## Known before running

In a smoke run, one Qwen3-4B replica reported room for 31,744 KV tokens (at `--max-model-len` 2048).
The secondary plan arm asks for 64 requests of up to 512 tokens per replica, 32,768. So vLLM may
preempt in that arm, although Lamport's memory model says the batch fits. That is part of what is
measured, not a reason to void or to change the point.

The primary point has room: one SmolLM3-3B replica reported 97,280 KV tokens at the real launch
arguments, against 65,536 for 128 requests of 512.

In the pilot, on a model outside the test and so not a result, the default arm's engine processes
used about 3 of the host's 4 CPU threads while serving, and the two replicas used far less. The
`k_frontend` control used as much as the default, yet was about as fast as the plan arm. The
hypothesis this raises is that host CPU may matter for the default arm. Telemetry reports CPU use,
and nothing is excluded for it.

## Pre-registration runs so far

None of them is a result. Their timings enter no forecast or verdict. Only the link figures feed
the forecasts. The pilot's timings informed the request counts and the expected lengths.

1. Smoke, 29 December 2026, Qwen3-4B: both launches served 4 requests with no errors, without
   `--enforce-eager`. Its link probe timed NCCL (3.97 GB/s, 97 us), but its log shows vLLM using its
   own all-reduce first, so that figure is not the one used (`smoke/link-nccl-first-run.json`).
2. Link only: failed, a bug in the probe at 16 MiB, above vLLM's size limit. No figure.
3. Link only, fixed: vLLM's all-reduce 3.57 GB/s and 61 us, NCCL 3.98 GB/s and 106 us
   (`smoke/link.json`). A different host from run 1.
4. Smoke, 1 January 2027, SmolLM3-3B, from the launch files as frozen then: 4 requests in each arm
   with no errors. Those files were then called `secondary.*`. They are now `primary.*`, with the
   same content. Its host had no peer to peer, which led to "Two kinds of host"
   (`smoke/excerpt-secondary.txt`).
5. Pilot, before the scored sessions. Pipeline only. The author keeps its full output. The small
   files are committed in `sessions/pilot-1/`: the printout of the final `check.py`, the host, the
   link, the run records and what each run added to the Triton cache.

6. Install check, 1 January 2027, after the pilot: the link measurement alone, with the pinned
   install. It installed the same 200 packages as the pilot. On a peer-to-peer host it measured
   vLLM's all-reduce at 3.58 GB/s and 70 us. That figure feeds no forecast.

| Pilot attempt | Date | Kernel version | Outcome | What changed because of it |
|---|---|---|---|---|
| 1 | 1 January 2027 | 1 | complete, 7 of 7 runs ok in 39 minutes, on a peer-to-peer host | fewer counted requests (from `10 x C` to the rule under "Requests"); sessions split anew, with a control session D; longer timeouts |

The points, the arms and the void rules were not changed after the pilot. Neither were the verdict
thresholds, but a verdict now needs the whole session to be usable (see "Rules for sessions"). With
the final request counts `gate.py` recomputed the simulated forecasts. The table under "Forecasts"
shows those. Against the first version, one figure moved at two decimals: boundary, no peer to peer,
calibrated, simulated, from 0.73 to 0.72.

The first smoke run changed two things in this protocol: how the JIT log line is treated, and the KV
capacity note above. This document was rewritten on 1 January 2027, before any scored run.

## Running it

From the repository root. `KAGGLE_USERNAME` and a Kaggle key must be in the environment.

```sh
experiments/t4x2_ab/push.sh pilot push
experiments/t4x2_ab/push.sh A push           # then B, C, D
experiments/t4x2_ab/push.sh A status
experiments/t4x2_ab/push.sh A fetch 1        # into a new /tmp/lamport-t4x2-a/session-1
python experiments/t4x2_ab/check.py <session directory>/out
python experiments/t4x2_ab/check.py <D directory>/out --plan-from <A directory>/out   # if d1, d2 are void
```

`BUILD_DIR` replaces `/tmp/lamport-t4x2-a`. `fetch` refuses an existing session directory. It gets
the latest run's output only, so fetch each session before pushing the next one of the same letter.

## Limits

- The link was measured at idle, not under load.
- Fixed lengths make requests finish together, so they move in waves.
- One engine version, random-token prompts, closed loop.
- Kaggle hosts differ and are shared virtual machines. A session speaks for the kind of host it got.
- The scorer's number comes from a single pair.
- Session B's A/A controls run at the secondary point. The boundary point is another model at a much
  smaller C, so the noise its verdict is held against was measured elsewhere.
- "Default" means Lamport's rule for this machine, tensor parallel 2. A plain `vllm serve` uses one
  GPU, and a user could choose `--data-parallel-size 2`.
- Per-card compute efficiencies come from one T4, not from this host.
- Telemetry itself uses some CPU. It samples both arms the same way.
- A server with two API server processes (`k_frontend`) may answer `/metrics` from one of them only.
- What this document says of vLLM's defaults (256 requests and 2,048 batched tokens per server on a
  T4, as many API servers as the data parallel size) and of why the JIT line appears comes from
  reading the source of vLLM 0.34.0, and of Triton 3.8.0 for the hook. Neither was tested on its own.
  The logs agree: in the pilot all 17 engine logs showed the line, and only priming added kernels.

## Deviations

None so far.
