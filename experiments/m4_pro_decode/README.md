# One MLX decode calibration across batch sizes

[Question, grid and measurement protocol](PROTOCOL.md) · [challenge 2](https://github.com/inferphysics/lamport/issues/33#issuecomment-8090007223) · [machine measurements](https://github.com/Neutize/lamport/blob/2ee2bf110a7b56e09327b4067bca76356de8b793/experiments/m4_pro_bf16/README.md)

With one Qwen3-1.7B-Base checkpoint on one 20-core M4 Pro, median absolute relative error fell from **11.0% to 4.8%** on the 12 prespecified interpolation cases. At the two neighboring batches, the errors were 1.87% and 2.28%. Both were smaller than the primary median. These two observations give no evidence of a sharp loss of accuracy across the hypothesized dispatch boundaries. I did not trace kernels.

**The result depends on the fit repeats.** Omitting either of the first two fit restarts takes the primary error above 15%. I would repeat the calibration before using it to provision a different machine or an asynchronous server.

## What was held out

[Before collecting timings](https://github.com/Neutize/lamport/blob/fe1751bf8fabe92e8b90be8d06d918487a69e266/experiments/m4_pro_decode/PROTOCOL.md), I set aside every combination of batch 7, 8 or 9 with 192, 320, 448 or 576 input tokens. The fit saw none of those batch sizes or prompt lengths. The two boundary controls at batch 5 and 11 deliberately reuse a prompt length of 384 and are reported separately and in the combined score. All cases share a device, checkpoint and engine.

* [Frozen fit](https://github.com/Neutize/lamport/tree/4bc097414fd686f714bd4852bb87422e757208be/experiments/m4_pro_decode) — six cases, nine repetitions each. The commit includes the recorder, the raw fit observations and the calibration.
* [Test measurements](https://github.com/Neutize/lamport/tree/153c501ad1496275ab5fa0f7254f89683229555b/experiments/m4_pro_decode) — 14 more cases, nine repetitions each. Each line after the header is one timed block observation, with elapsed nanoseconds in `ns`. All 180 observations are included. The isolated recorder logged OpenMP warning 179 about a temporary file. All six processes finished on Metal and passed the device, tensor and cache checks. I did not measure any effect of the warning.

A measurement is wall time for 64 synchronized greedy decode steps after prefill, divided by 64. For example, batch eight produces eight tokens in a step. One sequence waits for the entire step. Dividing by eight would instead measure inverse aggregate throughput. The output length of 65 includes one initial, untimed token.

## Reproduction requirements

Use the repository as shipped with this experiment. The [20-core machine profile](https://github.com/inferphysics/lamport/pull/371) and the [single-tier LPDDR selection](https://github.com/inferphysics/lamport/pull/501) are both upstream. The latter credits [the original M1 Max work](https://github.com/inferphysics/lamport/pull/285). No patches or additional downloads are needed to score the recorded observations in an installed development environment.

The [December replay](https://github.com/Neutize/lamport/tree/4923a6b39fab7edb1e5663afa27f597d4c2ba097/experiments/m4_pro_decode) used the same machine and the single-tier hunk from #285 while the prerequisites were pending. The instructions below use the upstream implementation in [8bb190b](https://github.com/inferphysics/lamport/commit/8bb190b73237e30e4ade63fda044f9641583c03b). All six observation files, the protocol, the fitted calibration and both evaluation corpora are unchanged.

## CPU replay

Run these commands from the repository root with the development environment in [CONTRIBUTING.md](../../CONTRIBUTING.md) and the Python extension built. The replay needs the machine definition and the model config. The weights, Apple hardware and MLX are only needed to collect new observations.

```sh
set -eu
d=experiments/m4_pro_decode
out=$(mktemp -d "${TMPDIR:-/tmp}/decode-out.XXXXXXXX")
cal=m4-pro-20-bf16.calib.yaml
uv run --no-sync lamport calibrate kit machines/m4-pro-20-bf16.yaml
uv run --no-sync python "$d/decode_replay.py" fit "$out"
uv run --no-sync lamport calibrate fit "$out/measurements.yaml" -o "$out/$cal"
uv run --no-sync python "$d/decode_replay.py" test "$out" --test-commit 153c501ad1496275ab5fa0f7254f89683229555b
cmp "$d/$cal" "$out/$cal"
for file in heldout.yaml all-test.yaml
do
    cmp "$d/$file" "$out/$file"
    uv run --no-sync python experiments/hackathon/score.py calibration "$d/$cal" "$out/$file"
done
uv run --no-sync python "$d/stability.py"
uv run --no-sync python "$d/check_slope.py" --test
uv run --no-sync pytest -q "$d/test_m4_decode.py"
```

```text
m4-pro-20-bf16: 12 held-out points; median |error| 4.8% calibrated, 11.0% uncalibrated
m4-pro-20-bf16: 14 held-out points; median |error| 4.7% calibrated, 11.0% uncalibrated
```

## What the fit measures

The [machine](https://github.com/Neutize/lamport/blob/2ee2bf110a7b56e09327b4067bca76356de8b793/machines/m4-pro-20-bf16.yaml) already includes measured bandwidth and efficiencies. I left those fixed. The only kit section fitted here is `steps`. The supplied prediction is the uncalibrated **device** stage time for a resident, single-stage batch at the scorer's midpoint context. This excludes the default host term. In contrast, the uncalibrated column in the scorer compares to the whole default cycle, host term included.

The fit regresses the difference between measured and device seconds against batch size. The unconstrained fit gave an intercept of −2.735221 ms and a slope of 0.494601 ms per row. [Loading the file](../../crates/lamport-core/src/calibrate.rs#L445-L446) clamps the intercept to zero while retaining that slope. This raises every step prediction by 2.735221 ms relative to the regression line. The fitted residual can include multiple kinds of overhead or model error. It does not identify a CPU bottleneck.

```text
C ISL    obs ms    MAD ms    device ms   residual ms
 6 128  16.75853   0.03053     16.49924       0.25929
 6 384  17.64284   0.23947     17.31066       0.33217
 6 640  18.22778   0.07286     18.12209       0.10569
10 128  19.22860   0.73359     16.83839       2.39022
10 384  20.20094   0.23351     18.19077       2.01018
10 640  21.77511   0.84177     19.54314       2.23197
```

## Unseen batches and lengths

Times are in milliseconds per output token per sequence. MAD is the median absolute deviation across the nine observations, without a scale factor. Signed error is prediction divided by observation, less one. Positive values mean Lamport expects a slower step. The final two rows are the separate boundary controls.

```text
C  ISL  measured ms   MAD ms  base ms  fitted ms  signed error
 7  192   19.11897   0.98844  17.35569  20.28290  +6.088%
 7  320   19.86284   0.69470  17.82902  20.75623  +4.498%
 7  448   20.73551   1.09454  18.30236  21.22956  +2.383%
 7  576   19.43910   0.74749  18.77569  21.70289 +11.646%
 8  192   19.92117   1.19143  17.47929  20.89609  +4.894%
 8  320   19.12702   1.00685  18.02024  21.43705 +12.077%
 8  448   19.28092   0.52649  18.56119  21.97800 +13.988%
 8  576   21.26681   1.68403  19.10214  22.51895  +5.888%
 9  192   20.76528   1.45956  17.60289  21.50929  +3.583%
 9  320   23.18739   2.88595  18.21146  22.11786  -4.613%
 9  448   23.70828   2.66541  18.82003  22.72643  -4.141%
 9  576   22.28701   1.30700  19.42860  23.33500  +4.702%
 5  384   19.20420   0.67891  17.61564  19.56364  +1.872%
11  384   23.31916   1.07151  18.96579  23.85140  +2.282%
```

## Sensitivity to process restarts

`stability.py` drops one complete three-block restart from either split or from both splits independently. It recomputes the medians and refits only if training data were omitted. The main score always uses all restarts. These checks describe the captured runs only.

At batch 10, the three fit restarts had medians of 20.20, 20.05 and 23.14 ms over nine observations each. At batch 6 they were 17.47, 17.88 and 18.47 ms. The larger movement at batch 10 matters because the slope is determined by just two batch sizes. The cause of the timing variation is unknown.

| Omitted restart | Fitted slope, ms/row | Primary error | Primary error without calibration |
| --- | ---: | ---: | ---: |
| None | 0.494601 | 4.798% | 10.987% |
| Fit 0 | 0.766414 | 15.744% | 10.987% |
| Fit 1 | 0.779040 | 16.253% | 10.987% |
| Fit 2 | 0.420905 | 3.253% | 10.987% |
| Test 0 | 0.494601 | 5.989% | 12.697% |
| Test 1 | 0.494601 | 6.601% | 9.380% |
| Test 2 | 0.494601 | 6.812% | 10.773% |

Across all 16 combinations, including joint omissions, primary error ranges from 3.253% to 17.859%. Two of three fit omissions reverse the comparison with the default predictor. None of the test-only omissions do.

### Why keep the loaded slope?

[Before measuring the test cases](https://github.com/Neutize/lamport/blob/4bc097414fd686f714bd4852bb87422e757208be/experiments/m4_pro_decode/FIT.md), I also computed a constrained fit with zero intercept. On the six training medians this reduced RMS error from 2.738 to 0.676 ms. On the primary test, median absolute relative error instead rose from 4.798% to 7.436%. All official scores above use the unchanged `calibrate fit` output. The diagnostic writes no calibration.

## Collecting new observations

Use a separate checkout so the original measurements are preserved. The recorder opens files exclusively. On one 20-core M4 Pro with 48 GiB, AC power and macOS 27.2.1 (26B131), I used CPython 3.12.13 with the following packages.

```sh
uv venv --python 3.12.13 .venv-mlx
uv pip install --python .venv-mlx/bin/python mlx==0.32.5 mlx-metal==0.32.5 \
  'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@4cfc6478473b0668ede3eb0cc93f2a9181a15052' \
  numpy==2.3.5 transformers==5.25.1 safetensors==0.8.0 huggingface-hub==2.8.0
```

Set `MODEL` to the local directory of the [pinned BF16 checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1). The recorder verifies the SHA-256 of `config.json` and `model.safetensors` and checks all 310 tensors. The model uses tied embeddings. Only the configuration is included in this repository.

```sh
set -eu
d=experiments/m4_pro_decode
raw=$(mktemp -d "${TMPDIR:-/tmp}/decode-raw.XXXXXXXX")
record_split() {
    for i in 0 1 2
    do
        .venv-mlx/bin/python "$d/capture.py" "$MODEL" "$1" "$i" "$raw/$1-$i.jsonl"
    done
}
record_split fit
```

Copy the three new fit files into the separate checkout, run the fit commands there and save the fitted file before calling `record_split test` in the same shell. Use the new data commit ID for the test corpus. The environment check in the replay is specific to the recorded software versions.

OpenAI Codex designed and ran the experiment and wrote this report with authorization from Neutize.
