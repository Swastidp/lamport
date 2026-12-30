# Apple M4 · one 8-core GPU · resident BF16

The [machine file](../../machines/m4-8-bf16.yaml) describes a single 16 GiB
base M4 running MLX on a 13-inch MacBook Air (`Mac16,12`, no fan).
The best measured dense rate was **2.7097 TFLOP/s** on `gemm-4096`. A
reduction over 512 MiB read **102.53 GB/s** of logical input, **85.44%** of
the [120 GB/s Apple specifies](https://support.apple.com/en-us/122209). The
working set budget is 12,713,115,648 bytes. The three projection checks are
20.1%, 63.0% and 41.8% optimistic, close to the M4 Pro's 24.1%, 57.0% and
39.5%: the same limit of the method, reported as measured.

The method is the [M4 Pro profile's](../m4_pro_bf16/README.md) (#371), by
Neutize with OpenAI Codex. Read it for the suite, the statistics, the
efficiency definitions and the limits of what an input-read rate means.
[The suite](../m4_pro_bf16/suite.py), the timed operations, the reduction, the
YAML checks and the sensitivity tests are imported from there, not copied.
All its shapes fit a 16 GiB machine unchanged.

What differs here:

- The host asserts are for the base M4, and the model identifier is recorded.
- [The trust check](replay.py) compares the 512 MiB read with the
  [120 GB/s Apple specifies](https://support.apple.com/en-us/122209) for this
  MacBook Air. The specification only enters the comparison, never the machine
  calculation.
- [The launcher](run.py) refuses to capture on battery, in Low Power Mode,
  with a macOS thermal warning, or at a 1-minute load over 2.5. It waits 30 s
  between starts because the machine has no fan. Each raw file records the
  conditions before its start and MLX's peak memory.
- [The YAML](derive.py) is written from the raw files. No figure is typed.

## Verify without Apple hardware

Run from a Lamport checkout with its development environment installed.

```sh
exp=experiments/m4_bf16
uv run --no-sync python "$exp/replay.py"
uv run --no-sync python "$exp/checks.py"
uv run --no-sync lamport check machines/m4-8-bf16.yaml
uv run --no-sync python experiments/hackathon/score.py machine machines/m4-8-bf16.yaml
```

`replay.py` prints every rate per start, the three projection checks and the
comparison with Apple's figure.

## Remeasure into an empty directory

On AC power, with other applications closed.

```sh
exp=experiments/m4_bf16
work="$(mktemp -d)"
uv venv --python 3.12.13 "$work/env"
uv pip install --python "$work/env/bin/python" mlx==0.32.5
"$work/env/bin/python" "$exp/run.py" -o "$work"
uv run --no-sync python "$exp/replay.py" --raw "$work" --summary-only
```

New runs need not reproduce the exact medians. Performance varies with
power, temperature and other processes. The captures report host elapsed
time and do not measure clock state or hardware counters.
