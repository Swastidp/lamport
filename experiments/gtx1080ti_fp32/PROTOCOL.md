# One Pascal device, three different computations

This is the measurement plan for [challenge 5](https://github.com/inferphysics/lamport/issues/36#issuecomment-8204757660). Use one NVIDIA GeForce GTX 1080 Ti and resident FP32 weights, activations and KV. The work is limited to components of a forward pass. No checkpoint, tokenizer, host transfers, graph construction, token sampling, serving software or overall throughput enters the measured times. The test of transfer uses the same kernels as the fit.

## Published reference

[NVIDIA's specifications](https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/products/10series/geforce-gtx-1080-ti.html) list “11 GB GDDR5X Standard Memory Config” and “484 Memory Bandwidth (GB/sec)”. Check the memory visible to the CUDA driver, both total and free. Use the lowest driver total of the three fit runs as device capacity, before workspace and any display use. Report the minimum free amount as a separate bound. Compare the measured input read rate to 484 decimal GB/s. A read kernel writes some results and performs additions. Report the actual gap without treating the two quantities as identical.

## What to measure

Use three fresh processes for fitting. Take the median device time within each run, then the median of the three runs for each operation. Report the range of run medians. Run the cases in forward, reverse and rotated order. Each case has three warm graph launches and 21 timed launches in the same stream. An event pair times one graph. Divide the elapsed time by the number of copies of its complete operation. Store raw event times, graph repetition counts and correctness witnesses. Exclude timing from the dependency and correctness smoke test. Discard a run interrupted by a foreign device user, host pressure, a change of device or a failed monitor. Keep valid slow runs and report failures.

* Read 512 MiB of distinct FP32 inputs. Each warp writes a partial sum. Count the input bytes once.
* Measure a square 4,096 × 4,096 × 4,096 SGEMM. Use its achieved dense FP32 rate as the reference for the compute block. It is an empirical reference, with no claim to peak instruction throughput.
* Measure four projections as one group. Use the [Qwen3-0.6B-Base config](../../models/qwen3-0.6b-base/config.json). The four shapes are fused QKV, attention output, fused gate and up, and down. Use 16 independent decode rows and 256 prefill rows. Each product costs 2mnk operations by the usual matrix-multiplication convention.
* Measure grouped-query attention for 16 requests with 512 positions each. Use scaled dot products, a stable softmax and a weighted sum of values. The numerator counts only the two matrix products, 4 times requests times query heads times sequence length times head width. The elapsed time includes the softmax. That matches the useful work counted in [the layer model](../../crates/lamport-core/src/cost/step.rs).
* Divide each of the last three measured operation rates by the square reference. Retain full precision until the final conversion to the file's units. Do not clip the ratios or replace a missing measurement with a value from a different operation. Check the observed memory and arithmetic values for consistency before freezing the machine.

## Checks after freezing the file

Reserve the second process group until the machine is written. Check 128 and 256 MiB reads, Qwen3 decode and prefill at different row counts, longer and shorter histories and the [Llama 3.2 1B dimensions](../../models/llama-3.2-1b/config.json). Use three fresh processes with the same timing rules. Predict the time of each isolated operation from the one fitted rate for that operation. Report every prediction and measured time, and signed relative error as predicted divided by measured minus one. Include the transfer failures. Do not revise the profile after seeing them. These are checks of resident operation times. They cannot substitute for a measured end-to-end latency.

The projection matrices use the model dimensions with synthetic FP32 entries, independent of the original checkpoint formats. Check exact partial sums and sampled SGEMM results against independent scalar arithmetic using small binary fractions. Check attention samples against a scalar reference in double precision with absolute error at most 0.0001. Record the actual session order and input seeds. Neither external training data nor private requests are used.
