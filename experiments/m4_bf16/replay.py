"""Recompute the base M4 resident BF16 profile and validate the machine file without Metal.

The reduction, checks and report are ../m4_pro_bf16/replay.py (#371). This file supplies the
base M4's name, published bandwidth and host facts.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from run import load_pro

pro = load_pro("replay")
HERE = Path(__file__).resolve().parent
MACHINE = "m4-8-bf16"
APPLE_GB_S = 120  # MacBook Air (13-inch, M4, 2025): https://support.apple.com/en-us/122209
profile = pro.profile


def reduce_capture(folder: Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """The M4 Pro function of the same name, with this host's asserts."""
    times: dict[str, list[float]] = {c.name: [] for c in pro.cases()}
    host: dict[str, Any] = {}
    previous = None
    for i in range(pro.RESTARTS):
        d = json.loads((folder / f"raw-{i}.json").read_text(encoding="utf-8"))
        start, end = (datetime.fromisoformat(d[k]) for k in ("start_utc", "end_utc"))
        assert start.tzinfo and end.tzinfo and end >= start
        assert previous is None or start >= previous
        previous = end
        assert d["seed"] == pro.SEED + i
        if i == 0:
            host = d["host"]
        assert d["host"] == host
        for c, row in zip(pro.order(i), d["timings"], strict=True):
            assert row["name"] == c.name and row["shape"] == list(c.shape)
            assert len(row["warmup_ns"]) == pro.WARMUP and len(row["samples_ns"]) == pro.REPEATS
            assert all(type(t) is int and t > 0 for t in row["warmup_ns"] + row["samples_ns"])
            times[c.name].append(median(row["samples_ns"]))
    assert host["gpu"] == "Apple M4" and host["gpu_count"] == 1 and host["gpu_cores"] == 8
    assert host["model"] == "Mac16,12"
    assert host["memory_type"].startswith("LPDDR")
    assert host["memory_size"] == host["hw_memsize"] == 16 * 2**30
    assert 0 < host["recommended"] <= host["memory_size"]
    return host, times


# The M4 Pro main() and check() read these from their own module.
pro.MACHINE, pro.APPLE_GB_S, pro.HERE, pro.reduce_capture = (
    MACHINE,
    APPLE_GB_S,
    HERE,
    reduce_capture,
)

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enable the checks")
    pro.main()
