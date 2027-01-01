# A diagnostic from the training data

The [protocol](PROTOCOL.md) and the file produced by `lamport calibrate fit` stay fixed for both official scores. I am recording the following additional check after fitting, before any test timings. It uses no new measurements or assumptions about the two test groups.

For these six medians the residual against the uncalibrated device stage has a fitted intercept of −2.735221 ms and a slope of +0.494601 ms/row. A negative extrapolation to batch zero does not describe a physical negative delay. [Loading the calibration](../../crates/lamport-core/src/calibrate.rs) sets that intercept to zero and retains the slope. That adds 2.735221 ms to each prediction relative to the regression line.

How different would the result be if the fit respected the same nonnegative constraints when estimating the slope? For this dataset the constrained optimum has intercept zero. With batch size `x` and measured residual `y`, the slope is `sum(x*y) / sum(x*x)`. At this solution the slope is positive and the derivative of squared error with respect to the intercept is nonnegative, so increasing the intercept cannot improve this convex fit.

From the repository root, `uv run --no-sync python experiments/m4_pro_decode/check_slope.py` reproduces these figures from the three fit files.

| Treatment | Slope in ms/row | RMS error on six training medians in ms |
| --- | ---: | ---: |
| Current load path | 0.494600727 | 2.738254 |
| Regression through zero | 0.172810059 | 0.675787 |

Once the test corpus is recorded, run the same command with `--test` to compare the two on the 12 unseen cases, all 14 cases and each boundary. This is a sensitivity check only. The script writes no calibration and makes no change to the planner or scorer.

OpenAI Codex prepared this check with authorization from Neutize.
