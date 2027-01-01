# Single-GPU transfer under a client limit

The static planner declined six batches that a server completed. In the most
constrained example, 16 clients on an RTX 4090 received all 48 answers from
Qwen3-32B-AWQ. The [server log][rtx] reports room for 7,168 KV tokens.
Even the prompts alone would need 16,384 tokens if all 16 were resident
together. A client can be waiting while another request runs.

The existing simulator admits fewer requests when the batch would exceed
memory. It finished all 41 loads, including those six. With calibration it predicted
3.87 s to first token and 342 output tokens/s for the example above. FastGPU
measured 32.48 s and 163.3 tokens/s. Completing the workload is only one test.

This [validation corpus](../../calibrations/public/corpus/fastgpu-test.yaml)
has 123 measurements from 41 loads, 11 launches and one publisher. No
parameters were fitted to it. The headline examples were public before this
analysis. This is a transfer check on a new source, with no claim of blindness.

## What transferred

Each cell gives the median absolute percentage error over the specified loads,
one vote per load. TPOT is the primary comparison. The two predictions use
the uncalibrated machine file and the existing vLLM calibration, respectively.
The RTX 4090 calibration is an [experimental kit][kit]. A100 and H100 use
the public files. A model counts as seen if its architecture ID occurs in
that device's fit, even with different quantization.

| Closed-loop simulation | Loads | TPOT, stock → calibrated | TTFT, stock → calibrated | Output rate, stock → calibrated |
|---|---:|---:|---:|---:|
| All | 41 | 33.43% → 14.20% | 47.18% → 41.08% | 55.53% → 15.78% |
| Model absent from fit | 30 | 35.17% → 16.18% | 49.37% → 43.18% | 60.01% → 16.94% |
| Model in fit | 11 | 25.28% → 8.36% | 41.00% → 35.72% | 32.28% → 9.76% |
| A100 | 15 | 38.29% → 15.76% | 48.34% → 47.55% | 62.38% → 15.53% |
| H100 | 16 | 39.62% → 20.44% | 54.79% → 43.34% | 58.63% → 27.45% |
| RTX 4090 | 10 | 11.64% → 7.45% | 16.16% → 14.97% | 14.30% → 9.33% |

Calibration made TPOT worse on 4/41 loads, TTFT on 9/41 and output rate on
2/41. In the six loads without a static prediction it made TTFT worse four
times. At 256 clients on [H100][h100], GPT-OSS 120B had a measured median
TTFT of 1.31 s. Simulation predicted 13.32 s uncalibrated and 16.25 s
calibrated, even though the uncalibrated rate was within 3% of 4,171.5 tokens/s.
The launch records cannot distinguish queueing, preemption or kernel costs.

### Same 35 loads, two ways to ask the planner

The [static predictor][static] prices a step with all C clients in service.
For TTFT it prefills a prompt alongside C − 1 decodes. It has no initial wave,
admission queue or drain. On the common support the following comparison
keeps its six misses out of **both** rows.

| Calibrated prediction | TPOT | TTFT | Output rate |
|---|---:|---:|---:|
| Static, 35/41 | 22.28% | 90.30% | 18.98% |
| Simulation on those 35 | 12.02% | 40.72% | 15.49% |
| Simulation on the other 6 | 24.92% | 71.92% | 29.31% |

The static TPOT error went from 41.13% to 22.28% for 35 loads and from
42.52% to 22.86% for 26 of the 30 unseen-model loads. Both static variants
declined the same configurations for all three metrics.

| Device | Model | Clients |
|---|---|---:|
| A100 and H100 | GPT-OSS 120B | 256 |
| H100 | Qwen3 32B AWQ | 256 |
| RTX 4090 | GPT-OSS 20B and Qwen3 8B FP8 | 256 |
| RTX 4090 | Qwen3 32B AWQ | 16 |

These are also the six cases where C × 1,024 exceeds the server's printed KV
token count. This coincidence was noticed during inspection. It is **not**
a filter or a residency estimate. In particular, the [cache summary][cache]
converts capacity at a particular sequence length to equivalent tokens.
GPT-OSS mixes sliding-window and full attention.

## Reproduce

From the root after [setup](../../CONTRIBUTING.md#setup), no GPU needed.

```sh
python experiments/public_calibration/fastgpu.py >loads.csv 2>errors.txt
python -m pytest -q tests/python/test_fastgpu.py
for file in calibrations/public/a100x8-nvlink.vllm.calib.yaml \
            calibrations/public/h100x8-nvlink.vllm.calib.yaml \
            experiments/rtx4090x4_calib/rtx4090x4.vllm.calib.yaml
do
    python experiments/hackathon/score.py calibration "$file" \
        calibrations/public/corpus/fastgpu-test.yaml
done
```

The last command checks static TPOT only. The CSV contains both methods,
seconds or output tokens/s, and signed errors of `100 × (prediction / observed − 1)`.
Empty prediction fields mean a rejected static batch. All other prediction
errors stop the replay. The summary gives the paired count, denominator,
median absolute errors and number made worse by calibration.

To verify the model sets, run the existing [InferenceX fetcher][fetch] if its
2026-12-17 snapshot is absent, then rederive the input digests.

```sh
python experiments/public_calibration/fetch_inferencemax.py
python experiments/public_calibration/fastgpu.py --check-fit >verified.csv
cmp loads.csv verified.csv
```

A100 has 40 usable ServeRoofline training points. Only Qwen3 32B overlaps.
H100 has 85 usable InferenceX points after three infeasible predictions.
Only GPT-OSS 120B overlaps. The 4090 kit's [step measurements][steps] were
on GPT-OSS 20B. The check refits that kit's original measurements to verify
its input digest and uses the original calibration file for predictions.
There is no FastGPU source in those inputs. Across the nine tracked corpus
files and that InferenceX snapshot, none of 5,848 existing observations
matched even on machine, engine, model, TP, clients, lengths and metric.

### Rebuild from the publisher

[FastGPU](https://fastgpu.co/llm-tokens-per-second) published the [dataset][data]
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The derived data retain that license. The changes select supported
configurations, normalize IDs and units, split metrics, and add an audit.
This command checks eight file digests and reads the timing program as data
only. It never starts a server.

```sh
dir=$(mktemp -d)
rev=c55d7ab7e7c831807c8ae7283cf57fbb9e465abf
url=https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks
mkdir -p "$dir/code" "$dir/raw"
for file in README.md code/time_serving.py llm-serving-gpu-benchmarks.csv \
            raw/A100-80GB.jsonl raw/H100-SXM.jsonl raw/RTX-4090.jsonl \
            raw/RTX-5090.jsonl raw/RTX-PRO-6000.jsonl
do
    curl -fLsS "$url/resolve/$rev/$file" -o "$dir/$file" || exit 1
done
python experiments/public_calibration/fastgpu_source.py "$dir" >"$dir/points.yaml"
cmp "$dir/points.yaml" calibrations/public/corpus/fastgpu-test.yaml
```

## Source audit

The [timer][timer] ran vLLM 0.36.0rc1.dev845+g22b45754a with PyTorch
2.14.0+cu132 on 26 December 2026. The five logs contain 134 events.
There are five headers, 25 server notes, 95 complete loads (16,685 requests),
four skips, three startup errors and two final markers. The other three logs
end with a startup error. Count only observed events.

| Disposition | Loads | Evidence |
|---|---:|---|
| Included | 41 | 7,111 requests on A100 SXM4 80GB, H100 SXM and RTX 4090 |
| Hardware not mapped | 43 | 19 on RTX 5090 and 24 on RTX PRO 6000 Blackwell Server Edition. A Max-Q profile would describe a different card. |
| Model not mapped on the other devices | 11 | Four Qwen4-35B-A3B-FP8 and seven Muse-Glimmer-1.5-30B-NVFP4 loads |
| Skipped by the four-minute estimate | 4 | Qwen3 32B AWQ at 256 on A100 and 5090, at 64 on 4090, and Muse at 256 on 4090 |
| Server did not start | 3 launches | RedHatAI Llama 3.3 70B W4A16 on A100, H100 and RTX PRO 6000 |

All 91 rows in the publisher's CSV agree with their JSONL measurements.
The remaining four raw loads are RedHatAI Qwen4-35B-A3B-NVFP4 on RTX 5090.
Each included record names its source file and line, checkpoint, client
limit, request count, wall time and server note. A published load contributes
one triplet. The shared source, common seeds and repeated loads on the same
server make these dependent observations. There are no request traces or
independent repetitions from which to estimate run-to-run variance.

### Request timing

The command sets a 4,096-token context limit and 256 sequence slots. Prefix
caching is off. An eight-request warm-up at eight clients uses seed 99.
Measured prompts contain 1,024 random tokens and generate 512 tokens with
EOS ignored. Client caps 1, 16, 64 and 256 correspond to 5, 48, 192 and
512 requests. The seed is 1,000 plus the cap. vLLM's [client semaphore][client]
limits outstanding requests. The number decoding at any instant is unknown.
The [simulation](fastgpu.py) uses these counts, a closed loop and the
[existing admission rule](../../python/lamport/simulate.py#L321-L341),
which reserves space at final request lengths. The [API server defaults][budget]
imply batch token budgets of 2,048 on A100 and 4090 and 8,192 on H100 in
balanced mode with chunked prefill. These are inferred defaults. The logs
do not report the resolved budgets. No overhead or queue correction is added.

[TPOT][tpot] divides each request's latency after first token by its number
of remaining tokens. The [reported medians][stats] are separate. Output
rate divides total generated tokens by benchmark wall time, including the
initial wave and final drain. The corpus stores that rate as a mean.
The extractor checks completion, both token totals and overlap between
the rounding intervals for duration (0.01 s) and rate (0.1 tokens/s).

A second check uses the available client time. For N nonnegative values
with median m, their sum is at least (⌊N/2⌋ + 1)m, including the case where
the middle two values are averaged. Apply this separately to first-token
time and TPOT, multiplying the latter bound by 511 for fixed-length answers.
Subtract half a rounding unit first (0.5 ms and 0.005 ms, respectively).
The combined lower bound on total request time cannot exceed the client cap
times the upper bound on wall time. This tests consistency and says nothing
about the median of a sum.

### Mapping assumptions

[FastGPU][data] reports one rented GPU per server. Use a single participating
device in `a100x8-nvlink`, `h100x8-nvlink` or `rtx4090x4`, with TP, PP and
DP all one. No inter-GPU bandwidth enters the comparison. The included
launches have no extra arguments. The server uses the [TP default][tp] and
[automatic KV dtype][kv]. Checkpoint revisions are missing from the logs.
These pinned configs document the mapping and cannot establish the exact
files loaded on the day.

| Published checkpoint | Lamport model | Weight and cache assumptions |
|---|---|---|
| [GPT-OSS 20B][g20] and [120B][g120] | `gpt-oss-20b`, `gpt-oss-120b` | MXFP4 experts, BF16 dense and KV. The configs match. The [dtype fallback][dtype] uses tensor metadata. |
| [Qwen3 8B FP8][q8] | `qwen3-8b` | FP8 checkpoint and BF16 KV. Only the quantization config differs. |
| [Qwen3 32B AWQ][q32] | `qwen3-32b` | Four-bit AWQ, group 128, represented as INT4. FP16 KV. Architecture matches, dtype, quantization and Transformers version differ. |

The nine AWQ loads are an approximation. The [plan builder][plan] uses
BF16 activations. The inferred FP16 KV format is absent from the local memory
tiers of the [A100](../../machines/a100x8-nvlink.yaml#L42),
[H100](../../machines/h100x8-nvlink.yaml#L26) and
[4090](../../machines/rtx4090x4.yaml#L27) profiles. The estimator accepts
the explicit format and [counts 16 bits for both formats](../../crates/lamport-core/src/machine/types.rs#L284).
A cost estimate does not certify that a deployment is supported.

In isolated copies, reducing the topology to one device, declaring FP16 KV
on the local tier, and replacing FP16 KV with BF16 in the diagnostic input
each left all 246 rows unchanged, including static rejections. No machine
file in this repository was modified. All nine AWQ loads remain in the totals.
The calibrated simulation's median TPOT error was 19.49% on these nine
and 11.74% on the other 32.

[data]: https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/tree/c55d7ab7e7c831807c8ae7283cf57fbb9e465abf
[timer]: https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/blob/c55d7ab7e7c831807c8ae7283cf57fbb9e465abf/code/time_serving.py#L89
[rtx]: https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/blob/c55d7ab7e7c831807c8ae7283cf57fbb9e465abf/raw/RTX-4090.jsonl
[h100]: https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks/blob/c55d7ab7e7c831807c8ae7283cf57fbb9e465abf/raw/H100-SXM.jsonl
[static]: ../../python/lamport/public.py#L437-L513
[plan]: ../../python/lamport/public.py#L624-L635
[fetch]: fetch_inferencemax.py
[kit]: ../rtx4090x4_calib/README.md
[steps]: ../rtx4090x4_calib/ch2/steps-raw.json
[g20]: https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json
[g120]: https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json
[q8]: https://huggingface.co/Qwen/Qwen3-8B-FP8/blob/220b46e3b2180893580a4454f21f22d3ebb187d3/config.json
[q32]: https://huggingface.co/Qwen/Qwen3-32B-AWQ/blob/0499c3ac83fdef8810b907a23894ba91e95eddd8/config.json
[cache]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/v1/core/kv_cache_utils.py#L1145-L1204
[client]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/benchmarks/serve.py#L1111-L1127
[budget]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/engine/arg_utils.py#L3163-L3197
[tpot]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/benchmarks/lib/utils.py#L161-L165
[stats]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/benchmarks/serve.py#L855-L869
[tp]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/config/parallel.py#L276
[kv]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/utils/torch_utils.py#L529-L556
[dtype]: https://github.com/vllm-project/vllm/blob/22b45754ab824e0c46dd482731087a3fb8adef4f/vllm/transformers_utils/model_arch_config_convertor.py#L206-L242
