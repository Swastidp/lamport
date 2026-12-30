# Decode calibration kit for a desktop NVIDIA RTX 5060 Ti 16 GB

**No measurements yet.** [Protocol](PROTOCOL.md) · [Downloads](downloads.json) ·
[One command](run.cmd) · [Offline replay](replay.py) · [Synthetic generator](synth.py)

Adapted from [../rtx4060_laptop](../rtx4060_laptop/) (protocol, probe, collector, replay,
sensitivity) by [lyjlcbhtq](https://github.com/lyjlcbhtq), merged as
[PR #356](https://github.com/inferphysics/lamport/pull/356). Prepared with an AI coding assistant.

## On the Windows PC

Copy this folder to the PC, close games, video and browsers, then in a terminal:

```bat
run.cmd
```

It first asks before fetching its own Python 3.12.10 (21 MB). It then lists 193 files
(2.02 GB) with size and hash, and asks again. `uv` must already be on PATH. No GPU toolkit,
WSL or admin rights are used. The PC needs the Microsoft Visual C++ Redistributable (x64); the
kit checks before downloading and never installs it.

- Time: about 25 minutes after the downloads (estimate, not measured). Downloads take about
  3 minutes at 100 Mbit/s.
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

For the pull request, copy `measurements.yaml`, `freeze.json`, `heldout.yaml` and the
calibration from `$o` into `experiments/rtx5060ti/` as well.

## Offline test (synthetic data, no GPU)

```sh
python -m pytest -q experiments/rtx5060ti/test_replay.py
python experiments/rtx5060ti/synth.py --study
```

`synth.py` writes **fake** timings from the cost model plus noise, only outside this folder,
labelled `SYNTHETIC`. They test the code. They say nothing about the card.
