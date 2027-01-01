"""Reconstruct the fit or the two evaluation corpora, with no MLX dependency."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
from datetime import datetime
from pathlib import Path

import yaml
from lamport import _core, public
from m4_grid import (
    BLOCKS,
    CONFIG,
    FIT,
    GRIDS,
    MACHINE,
    MODEL,
    PRIMARY,
    STARTS,
    STEPS,
    WEIGHTS,
    order,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILE = ROOT / "machines" / f"{MACHINE}.yaml"
PROFILE_SHA = "d002fd8d8feaecad0369a4ff5d99c106b0fbf173bc194698c0dbe28ca51d69dc"
MODEL_PATH = ROOT / "models" / MODEL / "config.json"
CALIB = f"{MACHINE}.calib.yaml"
ENV = (
    "Apple M4 Pro 20-core, 48 GiB, macOS 27.2.1 (26B131), Metal, MLX 0.32.5, "
    "MLX-LM 4cfc647, BF16 Qwen3-1.7B-Base, synchronous greedy decode"
)


def read_start(folder: Path, split: str, start: int):
    lines = (folder / f"{split}-{start}.jsonl").read_text(encoding="utf-8").splitlines()
    meta, *rows = [json.loads(line) for line in lines]
    day = datetime.fromisoformat(meta["utc"]).date().isoformat()
    if (meta["split"], meta["start"], meta["weights"]) != (split, start, WEIGHTS):
        raise ValueError("wrong split, start or weights")
    system = meta["system"]
    if (system["gpu"], system["cores"], system["memory"], system["count"]) != (
        "Apple M4 Pro",
        20,
        48 * 2**30,
        1,
    ):
        raise ValueError("unexpected GPU")
    if (system["mlx"], system["macos"], system["build"]) != (
        "0.32.5",
        "27.2.1",
        "26B131",
    ) or "4cfc647" not in system["mlx_lm"]:
        raise ValueError("unexpected software")
    expected = [(i, b, n) for i in range(BLOCKS) for b, n in order(split, start, i)]
    if [(r["block"], r["batch"], r["length"]) for r in rows] != expected:
        raise ValueError("corrupt recording order or missing observation")
    for r in rows:
        n = r["length"]
        if type(r["ns"]) is not int or r["ns"] <= 0 or r["steps"] != STEPS:
            raise ValueError("invalid timing or step count")
        if r["capacity"] != ((n + 255) // 256) * 256 or r["capacity"] < n + STEPS:
            raise ValueError("unexpected cache allocation")
    return system, day, rows


def collect(folder: Path, split: str, drop: int | None = None):
    groups = {key: [] for key in GRIDS[split]}
    systems, days = [], []
    for start in range(STARTS):
        system, day, rows = read_start(folder, split, start)
        systems.append(system)
        days.append(day)
        if start != drop:
            for r in rows:
                groups[r["batch"], r["length"]].append(r["ns"] / (STEPS * 1e9))
    if any(s != systems[0] for s in systems):
        raise ValueError("mixed environments")
    return groups, min(days)


def predict(calibration: Path | None, point: public.Point):
    """Replay a single synchronous batch. Return device and total seconds per step."""
    for file, expected in ((PROFILE, PROFILE_SHA), (MODEL_PATH, CONFIG)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"file differs from frozen input: {file.name}")
    cm = _core.CostModel(
        str(MODEL_PATH), str(PROFILE), "{}", str(calibration) if calibration is not None else None
    )
    contexts = [point.isl + point.osl / 2] * point.concurrency
    step = json.loads(cm.step(public._plan(point, "unified"), json.dumps({"contexts": contexts})))
    if not step["feasible"] or len(step["stage_times"]) != 1:
        raise ValueError("expected feasible single-device decode")
    device = step["stage_times"][0]
    if not math.isclose(step["cycle"], device + step["t_cpu"]):
        raise ValueError("unexpected overlap")
    return device, step["cycle"]


def corpus(folder: Path, split: str, revision: str, drop: int | None = None):
    groups, day = collect(folder, split, drop)
    base = f"https://github.com/Neutize/lamport/tree/{revision}/experiments/m4_pro_decode"
    rows = [
        dict(
            id=f"m4-{split}-{b}-{n}",
            model=MODEL,
            machine=MACHINE,
            engine="mlx-lm",
            engine_version="4cfc647",
            weight_format="bf16",
            kv_format="bf16",
            tp=1,
            dp=1,
            pp=1,
            concurrency=b,
            isl=n,
            osl=STEPS + 1,
            single_batch=True,
            metric="tpot",
            statistic="median",
            value=statistics.median(times),
            unit="s",
            source=dict(url=base, kind="open-benchmark", date=day, evidence="raw-file"),
            notes=f"Median from {split}-0.jsonl through {split}-2.jsonl. Synchronous greedy.",
        )
        for (b, n), times in groups.items()
    ]
    return rows, groups


def save(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=160), encoding="utf-8")


def kit(folder: Path, drop: int | None = None):
    # The fit only needs the design and timings. This temporary corpus is never published.
    rows, _ = corpus(folder, "fit", "fe1751bf8fabe92e8b90be8d06d918487a69e266", drop)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fit.yaml"
        save(path, {"points": rows})
        points = public.load_corpus(path)
    if [(p.concurrency, p.isl) for p in points] != list(FIT):
        raise ValueError("training grid changed")
    steps = [
        dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=predict(None, p)[0])
        for p in points
    ]
    return dict(machine=MACHINE, environment=ENV, steps=steps)


def report(folder: Path, out: Path, revision: str) -> None:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("specify the commit containing the raw test files")
    calib = out / CALIB
    measured = out / "measurements.yaml"
    if yaml.safe_load(measured.read_text()) != kit(folder):
        raise ValueError("measurement input differs from the recording")
    if yaml.safe_load(calib.read_text()) != yaml.safe_load(_core.calibrate_fit(str(measured))):
        raise ValueError("fit differs from calibrate fit")
    rows, groups = corpus(folder, "test", revision)
    save(out / "heldout.yaml", {"points": rows[: len(PRIMARY)]})
    save(out / "all-test.yaml", {"points": rows})
    print("C  ISL  measured ms   MAD ms  base ms  fitted ms  signed error")
    for p in public.load_corpus(out / "all-test.yaml"):
        _, base = predict(None, p)
        _, fit = predict(calib, p)
        mad = statistics.median(abs(x - p.value) for x in groups[p.concurrency, p.isl])
        print(
            f"{p.concurrency:2} {p.isl:4} {1000 * p.value:10.5f} {1000 * mad:9.5f} "
            f"{1000 * base:9.5f} {1000 * fit:9.5f} {fit / p.value - 1:+8.3%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=GRIDS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--test-commit")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.split == "fit":
        if (args.out / CALIB).exists():
            parser.error("use a fresh output folder")
        save(args.out / "measurements.yaml", kit(HERE))
    elif args.test_commit:
        report(HERE, args.out, args.test_commit)
    else:
        parser.error("test needs --test-commit")


if __name__ == "__main__":
    main()
