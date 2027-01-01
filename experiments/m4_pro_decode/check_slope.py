"""Diagnostic only. Compare clamping and a nonnegative least-squares fit to the six medians."""

from __future__ import annotations

import argparse
from math import isclose, sqrt
from statistics import mean, median

import decode_replay as replay
import yaml
from lamport import public
from m4_grid import PRIMARY


def slopes():
    """Use the zero-intercept face for this specific negative-intercept, positive-slope fit."""
    rows = replay.kit(replay.HERE)["steps"]
    xy = [(r["batch"], r["seconds"] - r["predicted_device_seconds"]) for r in rows]
    model = yaml.safe_load((replay.HERE / replay.CALIB).read_text(encoding="utf-8"))
    a, b = (model[key]["value"] for key in ("c0_s", "c1_s"))
    if a >= 0 or b <= 0:
        raise ValueError("this check assumes the negative-intercept fit in the report")
    through_zero = sum(x * y for x, y in xy) / sum(x * x for x, _ in xy)
    if through_zero <= 0 or sum(through_zero * x - y for x, y in xy) < 0:
        raise ValueError("check the active constraint")

    def rms(slope):
        return sqrt(mean((slope * x - y) ** 2 for x, y in xy))

    return [(b, rms(b)), (through_zero, rms(through_zero))]


def diagnostic() -> None:
    (clamped, _), (constrained, _) = slopes()
    actual, alternative = [], []
    for p in public.load_corpus(replay.HERE / "all-test.yaml"):
        device, _ = replay.predict(None, p)
        _, main = replay.predict(replay.HERE / replay.CALIB, p)
        if not isclose(main, device + p.concurrency * clamped, rel_tol=1e-10):
            raise ValueError("this build applies a different host term")
        actual.append(abs(main / p.value - 1))
        alternative.append(abs((device + p.concurrency * constrained) / p.value - 1))
    print("Median absolute errors, in order: primary, all, batch 5, batch 11")
    for label, v in (("loaded", actual), ("through zero", alternative)):
        print(f"{label}: {median(v[: len(PRIMARY)]):.4%} {median(v):.4%} {v[-2]:.4%} {v[-1]:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    options = parser.parse_args()
    for coeff, error in slopes():
        print(f"{coeff * 1000:.9f} ms/row, RMS {error * 1000:.6f} ms over the six fit medians")
    if options.test:
        diagnostic()
