# Decode calibration for a desktop NVIDIA RTX 5060 Ti 16 GB

[Protocol](PROTOCOL.md) · [Fit data](fit.csv) · [Held-out data](heldout.csv) · [Probe](probe.json) ·
[Telemetry](telemetry.csv) · [Freeze record](freeze.json) · [Downloads](downloads.json)

One desktop RTX 5060 Ti 16 GB, `Qwen3-0.6B-Base` in F16, synchronous llama.cpp `b13708` decode
(CUDA 13.5, Windows 11, driver 610.88), long prompts only.

## Held-out result

Median absolute error on ten unseen batch and prompt combinations fell from **25.7%** uncalibrated
to **0.6%** (0.59%). The worst point is off by 0.85%. The set was scored once.

| Batch | Prompt | Measured (ms) | MAD (ms) | Uncalibrated (ms) | Calibrated (ms) | Signed error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1792 | 10.7817 | 0.0290 | 8.0204 | 10.7019 | -0.74% |
| 12 | 1792 | 12.1866 | 0.0305 | 8.9643 | 12.1002 | -0.71% |
| 14 | 1792 | 13.5669 | 0.0096 | 9.9081 | 13.4984 | -0.50% |
| 18 | 1792 | 16.2877 | 0.0345 | 11.7959 | 16.2949 | +0.04% |
| 20 | 1792 | 17.8157 | 0.0398 | 12.7398 | 17.6932 | -0.69% |
| 10 | 2304 | 12.1957 | 0.0067 | 9.3311 | 12.1218 | -0.61% |
| 12 | 2304 | 13.8666 | 0.0233 | 10.5371 | 13.8041 | -0.45% |
| 14 | 2304 | 15.5756 | 0.0171 | 11.7432 | 15.4863 | -0.57% |
| 18 | 2304 | 18.8831 | 0.0455 | 14.1552 | 18.8508 | -0.17% |
| 20 | 2304 | 20.7094 | 0.0617 | 15.3613 | 20.5331 | -0.85% |

- Fitted on nine other points: read bandwidth 413.5 GB/s (92% of the 448 GB/s nominal, 33 probe
  reads), `c0` 0.688 ms per step, `c1` 0.193 ms per sequence.
- Nine of ten errors are negative: the fit is slightly fast, by about half a percent.
- Omitting the same block from both splits and refitting, for each of the 12 blocks, gives 0.56% to
  0.62% ([sensitivity.py](sensitivity.py)).

**What it does not show.** The fitted prompt range is narrow (1536 to 2560, 1.7x), so this
interpolation is easier than the RTX 4060 Laptop study's (3x). The two scores are not a like-for-like
comparison. Nothing here speaks for short prompts, batches below 8, other models or serving under load.

## Disclosures

- **Correction to the protocol.** [PROTOCOL.md](PROTOCOL.md) says no measurement or timing from this
  card existed when the split was chosen. That is wrong. The card had been timed before in separate
  private work, including this model in F16 with llama.cpp (`llama-bench`, one sequence, no prompt,
  128 new tokens) and single-sequence Qwen3-0.6B decode with another engine. No earlier run at any
  fit or held-out point, or with `llama-batched-bench`, is known. The AI session that prepared this
  entry had seen earlier timings of other models on this card. They were not given to the subagent
  that chose the grid, and none enters the fit. The
  [correction](https://github.com/inferphysics/lamport/issues/33#issuecomment-8224685082) was posted
  before the run. The file is unchanged so that its published hash holds.
- **Apps left open.** A browser, a code editor, a video player and another desktop app stayed open,
  although the protocol says to close video and browsers first.
- **Two text searches** ran on the PC, one during the bandwidth probe and one at the start of block 1.
- All 12 blocks completed without a failure or restart, and nothing was dropped or repeated.
- The [raw-result hashes](https://github.com/inferphysics/lamport/issues/33#issuecomment-8281123502)
  were posted before the fit.
- The machine file is the one shipped at `0d25d9a`, as the protocol says.
  [#499](https://github.com/inferphysics/lamport/pull/499) has since replaced its compute peaks with
  measured ones. The score is the same with that file and `main` at `023d9a9`.

Adapted from [../rtx4060_laptop](../rtx4060_laptop/) (protocol, probe, collector, replay,
sensitivity) by [lyjlcbhtq](https://github.com/lyjlcbhtq), merged as
[PR #356](https://github.com/inferphysics/lamport/pull/356). Prepared with an AI coding assistant.

## Run it again on a Windows PC

Copy this folder to the PC, close games, video and browsers, then in a terminal:

```bat
run.cmd
```

It first asks before fetching its own Python 3.12.10 (21 MB). It then lists 193 files
(2.02 GB) with size and hash, and asks again. `uv` must already be on PATH. No GPU toolkit,
WSL or admin rights are used. The PC needs the Microsoft Visual C++ Redistributable (x64); the
kit checks before downloading and never installs it.

- Time: measuring took 11.5 minutes here. Downloads take about 3 minutes at 100 Mbit/s.
- Disk: needs 8 GB free. Everything, including caches and temporary files, goes in `work\`.
  Deleting that folder removes it all.
- If it stops, run `run.cmd` again. Finished downloads and blocks are kept.
- `run.cmd --list` (after Python is there) prints the downloads and stops.

Afterwards copy these from `work\results\` into `experiments/rtx5060ti/`, where the publishable
results live: `fit.csv`, `heldout.csv`, `probe.json`, `telemetry.csv`, `run.json`,
`hashes.json`, and `failures.txt` if present. `engine.log` stays private: it can contain local
paths. `work/` is git-ignored. Do not open `heldout.csv`.

## Fit, freeze, score (on any machine with Lamport built)

Post the hashes in `hashes.json` on issue 33 first. Then, from the repository root:

```sh
x=experiments/rtx5060ti; o=results/rtx5060ti
python $x/replay.py fit $o
lamport calibrate fit $o/measurements.yaml -o $o/rtx5060ti-16g-1.calib.yaml
python $x/replay.py freeze $o
python $x/replay.py heldout $o
python experiments/hackathon/score.py calibration $o/rtx5060ti-16g-1.calib.yaml $o/heldout.yaml
python $x/sensitivity.py $o
```

To score the committed files directly:

```sh
python experiments/hackathon/score.py calibration experiments/rtx5060ti/rtx5060ti-16g-1.calib.yaml experiments/rtx5060ti/heldout.yaml
```

## Offline test (synthetic data, no GPU)

```sh
python -m pytest -q experiments/rtx5060ti/test_replay.py
python experiments/rtx5060ti/synth.py --study
```

`synth.py` writes **fake** timings from the cost model plus noise, only outside this folder,
labelled `SYNTHETIC`. They test the code. They say nothing about the card.
