"""Time a two-GPU all-reduce and fit ``t = alpha + bytes / beta``: the planner's cost of one
two-rank collective, so ``beta`` and ``alpha`` are a machine file's ``bytes_per_s`` and ``hop_ns``.

Both back ends vLLM 0.34.0 can use on two T4 are timed. It dispatches its own ``CustomAllreduce``
(peer to peer) first and falls back to NCCL, so ``vllm_custom`` is the one the machine file uses.

    torchrun --nproc_per_node=2 linkprobe.py OUT.json
"""

import json
import statistics
import sys
import time

FIT_BYTES = [4096 * 4**i for i in range(6)]  # 4 KiB .. 4 MiB: what one decode step sends
EXTRA_BYTES = [16 << 20, 64 << 20]  # reported, not fitted
WARMUP, RUNS = 10, 100


def fit(points):
    """Least-squares line through (bytes, seconds): (alpha_s, beta_bytes_per_s)."""
    n = len(points)
    mx, my = sum(b for b, _ in points) / n, sum(t for _, t in points) / n
    slope = sum((b - mx) * (t - my) for b, t in points) / sum((b - mx) ** 2 for b, _ in points)
    return my - slope * mx, 1 / slope


def main(out):
    import torch
    import torch.distributed as dist
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    custom = CustomAllreduce(group=dist.new_group(backend="gloo"), device=rank)
    backends = {"nccl": dist.all_reduce}
    if not custom.disabled:
        backends["vllm_custom"] = custom.custom_all_reduce
    doc = {"p2p_0_to_1": torch.cuda.can_device_access_peer(0, 1), "torch": torch.__version__,
           "fit_bytes": FIT_BYTES}  # fmt: skip
    for name, reduce in backends.items():
        times = {}
        sizes = FIT_BYTES + EXTRA_BYTES
        if name == "vllm_custom":  # from max_size up, vLLM goes to NCCL and this returns None
            sizes = [s for s in sizes if s < custom.max_size]
        for size in sizes:
            x = torch.empty(size // 2, dtype=torch.float16, device="cuda")
            ts = []
            for i in range(WARMUP + RUNS):
                x.fill_(rank + 1)
                dist.barrier()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = reduce(x)  # NCCL reduces in place (returns None), vLLM returns a new tensor
                torch.cuda.synchronize()
                if i >= WARMUP:
                    ts.append(time.perf_counter() - t0)
                assert bool(((x if y is None else y) == 3).all()), (name, size)
            times[size] = statistics.median(ts)
        alpha, beta = fit([(b, times[b]) for b in FIT_BYTES])
        doc[name] = {"median_s": times, "alpha_s": alpha, "beta_bytes_per_s": beta}
    if rank == 0:
        with open(out, "w") as f:
            json.dump(doc, f, indent=1)
        print(json.dumps(doc))
    custom.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
