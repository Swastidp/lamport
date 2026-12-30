"""Capture one set of synchronized MLX timings on one base M4. Run once per index.

Adapted from ../m4_pro_bf16/capture.py (#371). The suite, the timed operations and the
timing loop are imported from there unchanged. Only the host facts differ.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlx.core as mx
from run import conditions, load_pro

pro = load_pro("capture")


def machine() -> dict[str, Any]:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    info = mx.device_info(mx.gpu)
    assert info["device_name"] == "Apple M4"
    devices = json.loads(
        pro.command("/usr/sbin/system_profiler", "SPDisplaysDataType", "SPMemoryDataType", "-json")
    )
    (gpu,) = (
        g for g in devices["SPDisplaysDataType"] if g.get("sppci_model") == info["device_name"]
    )
    (mem,) = devices["SPMemoryDataType"]
    # Copy only an allowlist. Never serialize the full profiler response.
    return {
        "os": pro.command("/usr/bin/sw_vers", "-productVersion"),
        "build": pro.command("/usr/bin/sw_vers", "-buildVersion"),
        "model": pro.command("/usr/sbin/sysctl", "-n", "hw.model"),  # product line, not a serial
        "metal": gpu["spdisplays_mtlgpufamilysupport"],
        "mlx": version("mlx"),
        "gpu": info["device_name"],
        "gpu_count": mx.device_count(mx.gpu),
        "gpu_cores": int(gpu["sppci_cores"]),
        "memory_type": mem["dimm_type"],
        "hw_memsize": int(pro.command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        "memory_size": info["memory_size"],
        "recommended": info["max_recommended_working_set_size"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(pro.RESTARTS))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.o.exists():
        raise FileExistsError(args.o)
    before = conditions()
    host = machine()
    assert host["gpu_cores"] == 8 and host["gpu_count"] == 1
    assert host["hw_memsize"] == host["memory_size"] == 16 * 2**30
    assert host["memory_type"].startswith("LPDDR")
    seed = pro.SEED + args.index
    mx.random.seed(seed)
    start = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timings = [pro.measure(case) for case in pro.order(args.index)]
    doc = {
        "start_utc": start,
        "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": host,
        "conditions": before,
        "seed": seed,
        "timings": timings,
        "peak_memory_bytes": mx.get_peak_memory(),
    }
    with args.o.open("x", encoding="utf-8") as out:
        json.dump(doc, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
