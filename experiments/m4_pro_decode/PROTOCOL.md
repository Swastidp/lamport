# Does a decode calibration transfer across batch sizes?

[Challenge 2](https://github.com/inferphysics/lamport/issues/33#issuecomment-8090007223) on the [M4 Pro profile](https://github.com/inferphysics/lamport/pull/371). OpenAI Codex designed this protocol and is running it with authorization from Neutize.

## Question and range

The Metal implementation in [MLX 0.32.5](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L1425-L1466) can stream an aligned transposed BF16 matrix once for up to five vectors per pass. The wide path uses two passes for six to ten vectors. This is a hypothesis about a performance boundary. The source alone does not establish which kernels will run or how much traffic the caches absorb.

Fit the residual of a synchronous decode step against batch size inside that range. Test interpolation at **both unseen batches and unseen prompt lengths**. Measure two adjacent batches separately to see how far the same fit travels.

| Purpose | Batch sizes | Input tokens |
| --- | --- | --- |
| Fit | 6, 10 | 128, 384, 640 |
| Primary test | 7, 8, 9 | 192, 320, 448, 576 |
| Boundary test | 5, 11 | 384 |

Take the Cartesian product in each row. The boundary cases are fixed up front. Report the 12-point score, both individual boundary errors, and a second official score for all 14 test cases together.

## Capture before scoring

Use one Apple M4 Pro GPU with 20 cores, 48 GiB of unified memory, AC power and the system Metal driver. Use [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1), original BF16 weights and BF16 KV, MLX 0.32.5 and [MLX-LM 4cfc647](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052). Keep the model and cache on the GPU. This experiment is independent of the vLLM server timings in [the prompt study](https://github.com/inferphysics/lamport/pull/370).

* In each process load the checkpoint, verify its shape and precision, then warm up on a 64-token input. All untimed smoke checks use that input length. Use deterministic synthetic token IDs and ordinary non-quantized KV caches. Each case starts a new cache. All rows start and end together, without arrivals or early stopping.
* Prefill in chunks of at most 128, produce the first greedy output and synchronize. Time 64 more greedy steps with a monotonic clock, materializing the next token on every step. The model sees 65 output tokens including the first. At these lengths none of the timed steps needs another 256-position [KV allocation](https://github.com/ml-explore/mlx-lm/blob/4cfc6478473b0668ede3eb0cc93f2a9181a15052/mlx_lm/models/cache.py#L336-L375). Check the offsets and actual allocated capacity before and after. Exclude loading, prefill, tokenization and text decoding.
* For each split run three fresh processes, three complete blocks per process. Permute the order within each block with fixed seeds. Interleave boundary and primary tests. Preserve all completed blocks including slow ones. Record a failure or interruption and keep any partial record separate. Stop on a wrong device, precision, cache shape, token count or missing observation.
* One observation is elapsed nanoseconds divided by 64 and converted to seconds per token for one sequence. Do not divide again by the batch size. For each point use the median of its nine observations. Report median absolute deviation and signed errors. Also check sensitivity to dropping each of the three restarts in turn.

## Fit once

Use the unchanged resident machine in #371. Keep its independently measured bandwidth and efficiencies fixed. With the pinned model config and an uncalibrated single-stage plan, take the device stage time at the midpoint context, matching `public.Predictor` for a single batch. Supply the six measured and predicted step times to `lamport calibrate fit`. This fits the intercept and slope of the residual against batch size. The residual can include framework and device modeling error as well as host work.

Push the fit data, fitted file and capture/replay scripts before collecting either test set. No test time may enter fitting or machine selection. Use `experiments/hackathon/score.py calibration` with the project's single-tier LPDDR support (see [#285](https://github.com/inferphysics/lamport/pull/285)). Report any skips or clamped coefficients. A poor result stays in the report.
