"""Write a run's published result: ``baseline`` is always the engine default (PROTOCOL.md,
"Result files"). ``run.py`` runs this in the venv, which has ``lamport``.

    python publish.py RAW.json PUBLISHED.json F|R
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from lamport import bench


def arms_right(raw: dict, order: str) -> dict:
    """``raw`` (``lamport bench ab``'s output) with the arms in their true roles. Order R ran the
    plan first, as bench ab's "baseline", so its arms are swapped and the comparison redone."""
    if order != "R":
        return raw
    doc = {**raw, "baseline": raw["plan"], "plan": raw["baseline"]}
    doc["comparison"] = bench.finite(bench.compare(doc["baseline"], doc["plan"]))
    return doc


def publish(raw: Path, out: Path, order: str) -> None:
    if order != "R":
        shutil.copyfile(raw, out)  # unchanged, byte for byte
        return
    out.write_text(json.dumps(arms_right(json.loads(raw.read_text()), order), indent=2) + "\n")


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
