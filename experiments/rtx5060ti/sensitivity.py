"""Leave out the same block on each side and refit. Never writes to the submission.

Copied from ../rtx4060_laptop/sensitivity.py. `sensitivity.py OUT` refuses unless the freeze in
OUT still matches, the same check `replay.py heldout` makes.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from pathlib import Path

import replay
from collect import BLOCKS
from lamport import _core, public


def reduced(points, split: str, omit: int, tmp: Path, data: Path):
    rows = [
        replay.point(split, pp, pl, times[:omit] + times[omit + 1 :], data)
        for (pp, pl), times in points.items()
    ]
    path = tmp / f"{split}.yaml"
    replay.save(path, {"points": rows})
    return public.load_corpus(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=replay.HERE, help="has freeze.json")
    parser.add_argument("--data", type=Path, default=replay.HERE, help="has the collected files")
    args = parser.parse_args(argv)
    data = args.data.resolve()
    replay.check_freeze(data, args.out.resolve())
    fit, held = replay.observations("fit", data), replay.observations("heldout", data)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        measurements, calib = tmp / "inputs.yaml", tmp / "subset.calib.yaml"
        for omit in range(BLOCKS):
            train = reduced(fit, "fit", omit, tmp, data)
            replay.save(measurements, replay.kit(train, tmp, data))
            calib.write_text(_core.calibrate_fit(str(measurements)), encoding="utf-8")
            test = reduced(held, "heldout", omit, tmp, data)
            errors = [abs(replay.predict(str(calib), p)[1] / p.value - 1) for p in test]
            print(f"omit block {omit + 1}   median {statistics.median(errors):.3%}")


if __name__ == "__main__":
    main()
