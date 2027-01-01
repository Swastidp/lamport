# What transfers from one GTX 1080 Ti measurement?

A 512 MiB input stream reached **364.1 GB/s**. Its rate predicted the 128 and 256 MiB reads to within 0.6%. Reusing one projection rate across batches worked much less well. A model fitted at 16 decode rows underestimated the four-row products by 69.6% and overestimated the 32-row products by 95.3%.

The [machine](../../machines/gtx1080ti-fp32-1.yaml) describes one GeForce GTX 1080 Ti with all operands resident in GDDR5X. It covers synthetic FP32 operations with the dimensions of [Qwen3-0.6B-Base](../../models/qwen3-0.6b-base/config.json) and [Llama 3.2 1B](../../models/llama-3.2-1b/config.json). No model weights are required. Use these data to check memory budgets and individual operator costs. The experiment did not measure a serving engine or an end-to-end token rate.

## Recompute on a CPU

Start in the repository root with Lamport built as in [CONTRIBUTING.md](../../CONTRIBUTING.md).

```sh
p=experiments/gtx1080ti_fp32
lamport check machines/gtx1080ti-fp32-1.yaml
python experiments/hackathon/score.py machine machines/gtx1080ti-fp32-1.yaml
python "$p/replay.py"
python "$p/planner.py"
python "$p/serial.py"
python -m pytest -q tests/python/test_gtx1080ti_fp32.py
```

The scorer reports five measured source blocks. A source count does not quantify prediction accuracy. [replay.py](replay.py) checks the raw session order, operation shapes, input seeds, captured source hashes, device identity and rates. It checks four sampled outputs per product or kernel against a scalar reference. The same checks run at capture. Numerical spot checks leave other output elements untested.

## Inputs to the profile

The [protocol](PROTOCOL.md) specifies the fit and transfer groups. Three fresh processes ran each group. The device and source records are in [fit 0](fit-0.json), [fit 1](fit-1.json) and [fit 2](fit-2.json). Values in brackets span the three session medians. Each session records 21 raw CUDA event times per graph. The read, projection and attention graphs each contain four copies. The reference graph contains one product.

| Operation | Time per operation, µs [min, max] | Rate |
|---|---:|---:|
| Read 512 MiB | 1,474.496 [1,470.400, 1,480.960] | 364.105 GB/s |
| Dense 4,096-square SGEMM | 13,103.936 [13,097.984, 13,129.728] | 10.488 TFLOP/s |
| Four decode projections, 16 rows | 253.216 [253.168, 254.976] | 1.988 TFLOP/s |
| Four prefill projections, 256 rows | 921.344 [915.968, 943.104] | 8.741 TFLOP/s |
| Grouped-query attention, 16 requests at 512 positions | 194.816 [193.160, 195.568] | 0.344 TFLOP/s |

The three efficiency fractions use separate timings divided by the achieved SGEMM rate. The reference is specific to this library and shape. Each projection group includes QKV, output, gate and up combined, and down. The attention kernel performs a scaled dot product, a stable softmax and a weighted sum. Lamport counts multiply-adds in the two products. Softmax time is included in the denominator.

### Trust check

[NVIDIA's GTX 1080 Ti specifications](https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/products/10series/geforce-gtx-1080-ti.html) list “484 Memory Bandwidth (GB/sec)”. Dividing 536,870,912 input bytes by 1.474496 ms gives 364.105 decimal GB/s, **75.23% of that rating**, with a gap of 119.895 GB/s. The kernel reads a vector per lane four times and emits partial sums. The numerator counts input bytes only. This is an application read rate, with reduction overhead and no hardware traffic counter.

The driver reported 11,264 MiB. Its two CUDA memory queries agreed on 11,705,712,640 bytes total. The minimum free count immediately after context creation was 11,556,618,240 bytes. The file uses the CUDA total. An actual allocation must also fit the available memory, including workspace. The Rust planner applies its own reserve and returns a usable limit of 10,535,141,376 bytes. With 16 equal contexts its last feasible lengths were 2,220 for Qwen and 5,332 for Llama. [planner.py](planner.py) checks both sides of each modeled boundary. No server was run at those limits.

## Twelve separate transfer checks

The machine file and the replay program were frozen locally before collecting [test 0](test-0.json), [test 1](test-1.json) and [test 2](test-2.json). The capture files include UTC starts, input seeds and the compiled kernel digest. These local records are not an external timestamp service. For each operation, divide work by the fitted rate for that operation. Error is predicted time divided by observed time minus one. The median absolute error was **9.50%**, with substantial variation by operation.

| Operation | Predicted µs | Measured µs | Error |
|---|---:|---:|---:|
| Read 128 MiB | 368.624 | 370.616 | −0.54% |
| Read 256 MiB | 737.248 | 738.304 | −0.14% |
| Qwen decode, 4 rows | 63.304 | 208.304 | −69.61% |
| Qwen decode, 32 rows | 506.432 | 259.304 | +95.30% |
| Qwen prefill, 96 rows | 345.504 | 534.016 | −35.30% |
| Qwen prefill, 512 rows | 1,842.688 | 1,752.832 | +5.13% |
| Qwen attention, 128 positions | 48.704 | 51.968 | −6.28% |
| Qwen attention, 2,048 positions | 779.264 | 847.872 | −8.09% |
| Llama decode, 16 rows | 979.102 | 799.128 | +22.52% |
| Llama prefill, 256 rows | 3,562.530 | 3,211.984 | +10.91% |
| Llama attention, 512 positions | 194.816 | 180.432 | +7.97% |
| Llama attention, 1,024 positions, 8 requests | 194.816 | 160.752 | +21.19% |

## Where the planner's memory term helps

A [follow-up](FOLLOWUP.md) measured four projections and one attention operation in a single serial CUDA graph at 512 positions. The inputs are independent. The graph omits normalization, residuals, rotary embeddings and activations. Compare the measured component time with the first layer's compute term and with its modeled layer time, which accounts for reads and overhead. [serial.py](serial.py) reads [run 0](serial-0.json), [run 1](serial-1.json) and [run 2](serial-2.json) and evaluates the real Rust implementation.

| Model and rows | Measured µs | Compute µs | Read µs | Modeled layer µs | Layer error |
|---|---:|---:|---:|---:|---:|
| Qwen 4 | 277.248 | 112.008 | 218.896 | 223.896 | −19.24% |
| Qwen 16 | 447.232 | 448.032 | 357.130 | 453.032 | +1.30% |
| Qwen 32 | 747.472 | 896.064 | 541.442 | 901.064 | +20.55% |
| Llama 4 | 772.864 | 293.479 | 691.215 | 696.215 | −9.92% |
| Llama 16 | 1,023.696 | 1,173.918 | 760.332 | 1,178.918 | +15.16% |
| Llama 32 | 1,114.368 | 2,347.836 | 852.488 | 2,352.836 | +111.14% |

The read term dominates at four rows for both shapes. It brings the estimate closer to the serial time. At 32 rows the compute estimate dominates. Doubling the Llama batch from 16 to 32 almost doubled the model estimate while measured component time increased by 90.672 µs. Rates fitted at one batch therefore need a new check before use at another.

## Repeating the capture

The recorded host used Linux x86-64, Python 3.14.4, NVIDIA driver 580.196.07, a reported 250 W power limit, cuBLAS 12.9.3.13 and NVRTC 12.9.86. The Python capture uses the CUDA driver directly. CUDA 12.9 can still compile for this device, as explained in [NVIDIA's architecture support guide](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). The three measurement groups used the same CUDA binary and cuBLAS version. GPU clock rates and temperature can vary. The capture assumes one idle board. Setup, allocations, input generation, graph capture, warm-up and CPU output checks are outside the reported events.

In a clean Python environment on a single-card host, make the vendor libraries available as follows. Use a new directory for each reproduction. Keep the committed data intact.

```sh
python -m pip install nvidia-cublas-cu12==12.9.3.13 nvidia-cuda-nvrtc-cu12==12.9.86
lib=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$lib/nvidia/cublas/lib:$lib/nvidia/cuda_nvrtc/lib"
p=experiments/gtx1080ti_fp32
out=$(mktemp -d)
python "$p/capture.py" smoke 0 "$out/smoke.json" --cubin "$out/kernels.cubin"
for i in 0 1 2
do
    python "$p/capture.py" fit "$i" "$out/fit-$i.json"
done
```

For a new study, derive the rates from those new fit files and freeze the corresponding machine before collecting its test data. The supplied replay checks the committed profile against its own measurements. To repeat the original workloads against the fixed profile, continue with

```sh
for i in 0 1 2
do
    python "$p/capture.py" test "$i" "$out/test-$i.json"
done
for i in 0 1 2
do
    python "$p/serial.py" --capture "$i" --output "$out/serial-$i.json"
done
```

[Challenge 5 registration](https://github.com/inferphysics/lamport/issues/36#issuecomment-8204757660). @AutoclickerI is responsible for this entry. OpenAI Codex wrote the code, ran the measurements and drafted the report. DeepSeek assisted with review.
