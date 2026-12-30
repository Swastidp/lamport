# Single-card CUDA decode calibration: desktop RTX 5060 Ti 16 GB

Challenge 2. Split, regime, repeats, estimator, gates and exclusion rules are fixed here
before any measurement on this card. Base: Lamport `0d25d9a`.

Adapted from the [RTX 4060 Laptop study](../rtx4060_laptop/PROTOCOL.md) (protocol,
`probe.py`, `collect.py`, `replay.py`, `sensitivity.py`) by
[lyjlcbhtq](https://github.com/lyjlcbhtq), merged as
[PR #356](https://github.com/inferphysics/lamport/pull/356). That code closely matches the
[desktop RTX 4060 study](../rtx4060/PROTOCOL.md)'s. No timing from either enters this fit.
Prepared with an AI coding assistant; the submitter runs the hardware and is responsible.

## Hardware and engine

- One desktop `NVIDIA GeForce RTX 5060 Ti` 16 GB (36 SMs, 448 GB/s
  [nominal](https://www.pny.com/file%20library/company/support/product%20brochures/geforce%20graphics/english/rtx-5060-ti-16gb-dual-fan-brochure.pdf),
  32 MiB L2 per [TechPowerUp](https://www.techpowerup.com/gpu-specs/geforce-rtx-5060-ti-16-gb.c4246)),
  Windows 11 x64, driver `610.88`. The card may also drive the display. No driver, clock or
  power setting is changed.
- llama.cpp `b13708` (commit `237d04487`), `llama-batched-bench.exe`, Windows **CUDA 13.5**
  build. The source study used the 12.4 build. 13.5 carries native code for this card's
  architecture (`sm_120`); 12.4 would compile it from `sm_90` intermediate code.
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
  converted to F16 GGUF with the converter of the same commit. Its SHA-256 goes in `run.json`.
- Every download and its size and published hash: [downloads.json](downloads.json).
- Flags: `-dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 --poll 0
  --poll-batch 0 -b 2048 -ub 512`, with `-c` = 2816 cells x largest batch of the split.

## Split

| Split | Concurrent sequences | Prompt tokens per sequence | Steps | Points |
| --- | --- | --- | ---: | ---: |
| Fit | 8, 16, 24 | 1536, 2048, 2560 | 64 | 9 |
| Held out | 10, 12, 14, 18, 20 | 1792, 2304 | 64 | 10 |

Both axes are disjoint, and every held-out value lies inside the fitted range. A 32-token
prompt at each batch size warms each process up and is in neither split.

## Why this regime

- **Cache.** The smallest point caches 8 x 1536 x 112 KiB = 1.3 GiB of KV plus 1.1 GiB of
  weights, over 40 times the 32 MiB L2. All points stream from GDDR7, which is what the
  cost model assumes (every layer comes out read-bound).
- **Padding.** llama.cpp rounds the cached length up to a
  [multiple of 256](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-kv-cache.cpp#L1451-L1470).
  Every prompt is a multiple of 256, so all 64 steps of every point read `prompt + 256`
  tokens per sequence. The offset is the same per sequence everywhere, and `c1` absorbs it.
  A prompt that is not a multiple of 256 would break this.
- **Memory.** The largest point needs about 8.3 GiB for weights and KV (7.2 GiB KV buffer).
  16 GB leaves room for the display. The 8 GB source card stopped at 1536 tokens.
- **Long contexts.** The model has no free parameter for the cost of one cached token: the
  probed read rate fixes it. If the engine reads KV slower than the probe, the error grows
  with the distance of a held-out prompt from the middle of the fit, relative to the
  context. Here that is about 11%, against 20% on the source grid. In a synthetic stress
  (KV read at 90% of the probe, a made-up figure) the source grid stayed under 0.9% in 32%
  of runs and this grid in 92%. `synth.py --study` shows the second figure.
- **Limit of the claim.** This is a narrower relative window than the source study (prompt
  range 1.7x against 3x), so the interpolation is easier. The result says nothing about
  short contexts, batches below 8 or other models.

The grid was chosen from the cost model and the public data above. No timing from this card
existed when it was chosen.

## Repeats and order

12 paired blocks. Each block is two fresh processes, one per split. Odd blocks run the fit
split first, even blocks the held-out split first, so slow drift in clocks or temperature
reaches both equally. Prompt and batch order rotate by block. The source study ran 8 blocks;
12 narrows the medians.

## Gates, before every process and before the probe

Three `nvidia-smi` readings in a row, 2 s apart, must all show: the expected card and driver,
temperature at most 60 C, at least 11,000 MiB free, utilisation at most 10%. The collector
waits up to 10 minutes. Close games, video and browsers first. Temperature, power, clocks,
performance state and throttle reasons are logged before and after each process. They are
reported, and never used to drop data.

**Limit:** clocks and power are read between processes, not under load, so throttling during
timing would not be seen directly.

## Estimator

1. `probe.py`: sequential 128-bit reads of 144, 288 and 432 MiB (4.5x to 13.5x L2), 4
   warm-up and 11 timed trials each, checked against a CPU XOR. Dense FP16 and BF16 peaks
   are recorded too.
2. A point is the median over the 12 blocks of `t_tg / 64` seconds per step.
3. `lamport calibrate fit` on the 33 reads and the 9 fit points: tier read bandwidth, `c0`
   and `c1`. Nothing else is fitted. The machine file is used as shipped at the base commit;
   its compute peaks cannot affect a read-bound prediction. The pull request may add the
   measured peaks to it afterwards, only if the scorer's output is unchanged.
4. `score.py calibration` on the 10 held-out points. MAD and signed error are reported.

## Exclusion rules

- None for slow or odd values. Every completed block, row and point stays.
- A process that fails or prints an incomplete grid records nothing. It is logged in
  `failures.txt` and the same half-block is run again. Probe failures and Ctrl+C are logged
  there too.
- A reboot or a killed window writes no line there. It leaves only a missing end marker: a `pre`
  row in `telemetry.csv` with no `post` row. During the probe or a download it leaves no record.
- The kit refuses to continue if the driver, the model file or the kit's own code differs
  from the first launch. If that happens, or the run cannot be finished for a reason
  unrelated to its timings, the whole run (both splits) is discarded and restarted at block 1,
  only if no held-out value has been read, and the write-up says so.

## Single shot

1. Before measuring: the split above and the SHA-256 of this file are posted on issue #33.
2. At the end of collection the kit writes `hashes.json`: the SHA-256 of `fit.csv`,
   `heldout.csv` and `run.json`. These hashes are posted on issue #33 before the fit.
3. Then fit from `fit.csv` and `probe.json` only, and `replay.py freeze` records the hashes of
   the inputs, `heldout.csv` and the calibration. No held-out value is shown or fitted before
   that; the kit and `freeze` only check and hash the file. `replay.py heldout` and
   `sensitivity.py` refuse to run if anything changed since the freeze.
4. The held-out set is scored once and that number is the submission, whatever it is. No
   second run, no other held-out set, no change afterwards to the regime, blocks, estimator
   or anything that moves the score. Leave-one-block-out (`sensitivity.py`) is descriptive only.
