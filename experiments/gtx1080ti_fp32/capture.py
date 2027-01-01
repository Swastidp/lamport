"""Capture one independent, resident, single-device graph measurement."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from design import SAMPLES, SEEDS, WARM, Case, cases, check_row, check_values, positions, sources
from device import Device, Int, Pointer


def operation(
    d: Device, case: Case, seed: int
) -> tuple[Callable[[], None], list[tuple[Pointer, int]]]:
    if case.kind == "read":
        size = case.work() // 4
        src = d.buffer(size, seed)
        sums = d.buffer(size // 512)
        return lambda: d.launch("read_only", size // 4096, 256, 0, src, sums), [(sums, size // 512)]
    if case.kind == "attention":
        b, h, k, n, width = case.gqa()
        q = d.buffer(b * h * width, seed)
        keys = d.buffer(b * k * n * width, seed + 1)
        values = d.buffer(b * k * n * width, seed + 2)
        target = d.buffer(b * h * width)

        def attention() -> None:
            d.launch(
                f"gqa{width}", b * h, 128, n * 4, q, keys, values, target, Int(h), Int(k), Int(n)
            )

        return attention, [(target, b * h * width)]
    tasks = []
    outputs = []
    for i, (m, k, n) in enumerate(case.projections()):
        left = d.buffer(m * k, seed + 2 * i)
        right = d.buffer(k * n, seed + 2 * i + 1)
        z = d.buffer(m * n)
        tasks.append((left, right, z, m, k, n))
        outputs.append((z, m * n))

    def group() -> None:
        for a, b, z, m, k, n in tasks:
            d.multiply(a, b, z, m, k, n)

    return group, outputs


def run(d: Device, phase: str, session: int) -> dict[str, Any]:
    seed = 137 if phase == "smoke" else SEEDS[phase][session]
    document = {
        "session": session,
        "seed": seed,
        "phase": phase,
        "started": datetime.now(timezone.utc).isoformat(),
        "device": d.meta,
        "sources": sources(),
        "rows": [],
    }
    rows = []
    for case in cases(phase, session):
        fn, outputs = operation(d, case, seed)
        d.wait()
        times = d.measure(fn, case.copies, WARM, SAMPLES)
        checked = [[d.element(handle, i) for i in positions(length)] for handle, length in outputs]
        d.clear()
        rows.append(
            {
                "key": case.key,
                "shape": case.shapes(),
                "copies": case.copies,
                "graph_ms": [] if phase == "smoke" else times,
                "checks": checked,
            }
        )
    # Check scalar results only after the last timed operation.
    for item, r in zip(cases(phase, session), rows, strict=True):
        if phase == "smoke":
            error = check_values(item, seed, r["checks"])
        else:
            error = check_row(item, seed, r)
        print(item.key, "maximum sample error", error)
    document["rows"] = rows
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "fit", "test"))
    parser.add_argument("session", type=int, choices=(0, 1, 2))
    parser.add_argument("output", type=Path)
    parser.add_argument("--cubin", type=Path, help="Keep the NVRTC binary for disassembly")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    d = Device()
    d.compile(args.cubin)
    document = run(d, args.phase, args.session)
    with args.output.open("x", encoding="utf-8") as dst:
        json.dump(document, dst, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main()
