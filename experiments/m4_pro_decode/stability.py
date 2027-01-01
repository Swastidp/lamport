"""Check how the error changes if one restart of either split is missing."""

from __future__ import annotations

import statistics
import tempfile
from pathlib import Path

import decode_replay as replay
import yaml
from lamport import _core, public
from m4_grid import BOUNDARY, GRIDS, PRIMARY, STARTS


def describe_fit() -> None:
    groups, _ = replay.collect(replay.HERE, "fit")
    print("C ISL    obs ms    MAD ms    device ms   residual ms")
    for (batch, length), r in zip(groups, replay.kit(replay.HERE)["steps"], strict=True):
        obs, predicted = r["seconds"], r["predicted_device_seconds"]
        mad = statistics.median(abs(x - obs) for x in groups[batch, length])
        print(
            f"{batch:2} {length:3} {obs * 1000:9.5f} {mad * 1000:9.5f}"
            f" {predicted * 1000:12.5f} {(obs - predicted) * 1000:13.5f}"
        )


def compare(folder: Path):
    points = public.load_corpus(replay.HERE / "all-test.yaml")
    if [(p.concurrency, p.isl) for p in points] != list(GRIDS["test"]):
        raise ValueError("test grid changed")
    # Each split has three independent process starts. Avoid assuming a pairing.
    omissions = (None, *range(STARTS))
    runs = {drop: replay.collect(replay.HERE, "test", drop)[0] for drop in omissions}
    for fit_drop in omissions:
        path = replay.HERE / replay.CALIB
        if fit_drop is not None:
            measurements = folder / "measurements.yaml"
            replay.save(measurements, replay.kit(replay.HERE, fit_drop))
            path = folder / replay.CALIB
            path.write_text(_core.calibrate_fit(str(measurements)), encoding="utf-8")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        predictions = [replay.predict(path, p)[1] for p in points]
        for test_drop, groups in runs.items():
            errors = [
                abs(pred / statistics.median(groups[p.concurrency, p.isl]) - 1)
                for pred, p in zip(predictions, points, strict=True)
            ]
            yield (
                fit_drop,
                test_drop,
                raw["c0_s"]["value"],
                raw["c1_s"]["value"],
                statistics.median(errors[: len(PRIMARY)]),
                statistics.median(errors),
                *errors[-len(BOUNDARY) :],
            )


def restart_table():
    """Within each fit restart and batch, take the median over three lengths and three blocks."""
    for start in range(STARTS):
        rows = replay.read_start(replay.HERE, "fit", start)[2]
        yield tuple(
            statistics.median(r["ns"] / r["steps"] / 1e6 for r in rows if r["batch"] == batch)
            for batch in sorted({p[0] for p in GRIDS["fit"]})
        )


def default_errors():
    points = public.load_corpus(replay.HERE / "heldout.yaml")
    base = [replay.predict(None, p)[1] for p in points]
    for drop in (None, *range(STARTS)):
        groups = replay.collect(replay.HERE, "test", drop)[0]
        yield statistics.median(
            abs(pred / statistics.median(groups[p.concurrency, p.isl]) - 1)
            for pred, p in zip(base, points, strict=True)
        )


if __name__ == "__main__":
    describe_fit()
    print("Omitted fit/test restart, raw c0/c1 (ms), median |error| on 12/14, |error| on 5/11")
    with tempfile.TemporaryDirectory() as tmp:
        for i, j, a, b, primary, both, five, eleven in compare(Path(tmp)):
            print(
                f"{i!s:>4} {j!s:>4} {a * 1000:10.6f} {b * 1000:10.6f}"
                f" {primary:8.3%} {both:8.3%} {five:8.3%} {eleven:8.3%}"
            )

    print("Fit medians per restart, ms at batch 6 and 10")
    for start, (six, ten) in enumerate(restart_table()):
        print(f"{start:4} {six:10.5f} {ten:10.5f}")
    print("Uncalibrated primary errors with all test restarts, then omitting 0, 1, 2")
    print(" ".join(f"{v:.3%}" for v in default_errors()))
