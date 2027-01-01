"""Measure the five serial operations in FOLLOWUP.md without changing the profile."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from capture import operation
from design import (
    HERE,
    LLAMA,
    QWEN,
    ROOT,
    SAMPLES,
    WARM,
    Case,
    check_values,
    positions,
    require,
    sources,
)
from device import Device

ADDITIONAL = ("FOLLOWUP.md", "serial.py")
REUSE = 4
N = 512
SEEDS = (1619, 1777, 1481)


def ordering(index: int) -> list[tuple[str, int]]:
    pairs = [(name, batch) for name in (QWEN, LLAMA) for batch in (4, 16, 32)]
    return [pairs, list(reversed(pairs)), pairs[3:] + pairs[:3]][index]


def fingerprints() -> dict[str, str]:
    return sources() | {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in ADDITIONAL}


def sample(d: Device, name: str, batch: int, seed: int) -> dict:
    projections, first = operation(d, Case("rows", "decode", batch, name), seed)
    attention, last = operation(d, Case("gqa", "attention", batch, name, N), seed + 20)
    d.wait()

    def sequence() -> None:
        projections()
        attention()

    ms = d.measure(sequence, REUSE, WARM, SAMPLES)
    checks = [[d.element(ptr, j) for j in positions(count)] for ptr, count in first + last]
    d.clear()
    return dict(model=name, rows=batch, length=N, checks=checks, graph_ms=ms)


def verify(data: dict, idx: int, ref: dict) -> None:
    require(data["index"] == idx and data["seed"] == SEEDS[idx], "session")
    require(data["sources"] == fingerprints(), "capture changed")
    require(
        {k: v for k, v in data["device"].items() if k != "free_bytes"}
        == {k: v for k, v in ref.items() if k != "free_bytes"},
        "device environment",
    )
    for (name, b), row in zip(ordering(idx), data["operations"], strict=True):
        require((row["model"], row["rows"], row["length"]) == (name, b, N), "case order")
        import math

        require(
            len(row["graph_ms"]) == SAMPLES
            and all(math.isfinite(t) and t > 0 for t in row["graph_ms"]),
            "timing data",
        )
        check_values(Case("rows", "decode", b, name), SEEDS[idx], row["checks"][:4])
        check_values(Case("gqa", "attention", b, name, N), SEEDS[idx] + 20, row["checks"][4:])


def capture(idx: int, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    start = datetime.now(timezone.utc).isoformat()
    d = Device()
    d.compile()
    rows = [sample(d, name, b, SEEDS[idx]) for name, b in ordering(idx)]
    data = dict(
        started=start,
        device=d.meta,
        seed=SEEDS[idx],
        index=idx,
        sources=fingerprints(),
        operations=rows,
    )
    verify(data, idx, d.meta)
    with path.open("x", encoding="utf-8") as dst:
        json.dump(data, dst, indent=2, allow_nan=False)
        dst.write("\n")


def report() -> None:
    from lamport import _core
    from replay import MACHINE, load

    fit = load("fit")[0]["device"]
    times: dict[tuple[str, int], list[float]] = {}
    for i in range(3):
        data = json.loads((HERE / f"serial-{i}.json").read_text(encoding="utf-8"))
        verify(data, i, fit)
        for row in data["operations"]:
            times.setdefault((row["model"], row["rows"]), []).append(
                median(row["graph_ms"]) * 1e3 / REUSE
            )
    plan = json.dumps(
        {k: "fp32" for k in ("weight_format", "act_format", "compute_format", "kv_format")}
    )
    print("batch, measured us [min,max] compute us, read us, layer us, compute error, layer error")
    for (model, b), vals in times.items():
        cm = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(MACHINE))
        r = json.loads(cm.step(plan, json.dumps({"contexts": [N] * b})))
        require(r["feasible"], "capacity")
        layer = r["layers"][0]
        t = median(vals)
        comp, read, full = (layer[k] * 1e6 for k in ("t_comp", "t_read", "t_layer"))
        print(
            f"{model} {b} {t:.3f} [{min(vals):.3f}, {max(vals):.3f}] "
            f"{comp:.3f} {read:.3f} {full:.3f} {comp / t - 1:+.2%} {full / t - 1:+.2%}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=int, choices=(0, 1, 2))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.capture is None:
        report()
    elif args.output is not None:
        capture(args.capture, args.output)
    else:
        p.error("supply --output to capture")
