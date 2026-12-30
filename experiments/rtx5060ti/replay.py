"""Fit, freeze, then score: `replay.py fit OUT`, `freeze OUT`, `heldout OUT`.

Adapted from ../rtx4060_laptop/replay.py. `freeze` only hashes the held-out CSV; its values are
parsed by `heldout`, which refuses unless that file, the calibration and its inputs still match.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import statistics as stats
import tempfile
from pathlib import Path

import yaml
from collect import BLOCKS, FIELDS, GRID, STEPS, WARM, check_rows
from lamport import _core, public

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MACHINE, MODEL = "rtx5060ti-16g-1", "qwen3-0.6b-base"
MACHINE_PATH = ROOT / "machines" / f"{MACHINE}.yaml"
CONFIG = ROOT / "models" / MODEL / "config.json"
ENV = "Windows x64, NVIDIA 610.88, llama.cpp b13708 CUDA 13.5, F16 GGUF, f16 KV, FA on"
SOURCE = "https://github.com/inferphysics/lamport/blob/main/experiments/rtx5060ti"


def synthetic(data: Path) -> bool:
    """True for synth.py output. Those files must never pass as measurements."""
    return json.loads((data / "probe.json").read_text(encoding="ascii")).get("synthetic", False)


def observations(split: str, data: Path = HERE):
    prompts, batches = GRID[split]
    groups = {(pp, pl): [] for pp in prompts for pl in batches}
    with (data / f"{split}.csv").open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{split}: unexpected columns")
        rows = list(reader)
    if len(rows) != BLOCKS * (len(prompts) + 1) * len(batches):
        raise ValueError(f"{split}: wrong number of rows")
    for block in range(1, BLOCKS + 1):
        current = [row for row in rows if int(row["block"]) == block]
        check_rows(current, split, block)
        for row in current:
            pp, pl = int(row["pp"]), int(row["pl"])
            if pp != WARM:
                groups[pp, pl].append(float(row["t_tg"]) / STEPS)
    return groups


def point(split: str, pp: int, pl: int, times: list[float], data: Path = HERE):
    with (data / "telemetry.csv").open(encoding="ascii", newline="") as f:
        date = next(csv.DictReader(f))["utc"][:10]
    fake = "SYNTHETIC-" if synthetic(data) else ""
    return {
        "id": f"{fake}5060ti-{split}-c{pl}-p{pp}",
        "source": {
            "url": f"{SOURCE}/{fake}{split}.csv",
            "kind": "open-benchmark",
            "date": date,
            "evidence": "raw-file",
        },
        "engine": "llama.cpp",
        "engine_version": "b13708",
        "model": MODEL,
        "machine": MACHINE,
        "tp": 1,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "single_batch": True,
        "concurrency": pl,
        "isl": pp,
        "osl": STEPS,
        "metric": "tpot",
        "statistic": "median",
        "value": stats.median(times),
        "unit": "s",
    }


def save(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=180), encoding="utf-8")


def predict(calibration: str | None, p):
    model = _core.CostModel(str(CONFIG), str(MACHINE_PATH), "{}", calibration)
    state = {"contexts": [p.isl + p.osl / 2] * p.concurrency}
    step = json.loads(model.step(public._plan(p, "gddr"), json.dumps(state)))
    if not step["feasible"] or len(step["stage_times"]) != 1:
        raise ValueError(f"{p.id}: expected one feasible resident stage")
    device = step["stage_times"][0]
    if not math.isclose(step["cycle"], device + step["t_cpu"]):
        raise ValueError("unexpected overlap")
    return device, step["cycle"]


def kit(points, tmp: Path, data: Path = HERE):
    probe = json.loads((data / "probe.json").read_text(encoding="ascii"))
    doc = {
        "machine": MACHINE,
        "environment": ("SYNTHETIC, not a measurement. " if synthetic(data) else "") + ENV,
        "bandwidth": [
            {"tier": "gddr", "bytes": int(mib) * 1024**2, "seconds": ms / 1000}
            for mib, samples in probe["read_mib_ms"].items()
            for ms in samples
        ],
    }
    bw, calib = tmp / "bw.yaml", tmp / "bw.calib.yaml"
    save(bw, doc)
    calib.write_text(_core.calibrate_fit(str(bw)), encoding="utf-8")
    doc["steps"] = [
        {
            "batch": p.concurrency,
            "seconds": p.value,
            "predicted_device_seconds": predict(str(calib), p)[0],
        }
        for p in points
    ]
    return doc


def report(points, groups, calib: Path) -> None:
    print("C   ISL   ms/step  MAD ms    base ms   fit ms   signed error")
    for p in points:
        _, base = predict(None, p)
        _, fitted = predict(str(calib), p)
        mad = stats.median(abs(t - p.value) for t in groups[p.isl, p.concurrency])
        print(
            f"{p.concurrency:2d} {p.isl:4d} {1000 * p.value:9.4f} {1000 * mad:7.4f}"
            f" {1000 * base:10.4f} {1000 * fitted:8.4f} {fitted / p.value - 1:+10.2%}"
        )


def frozen(data: Path, out: Path) -> dict[str, str]:
    files = [data / "fit.csv", data / "heldout.csv", data / "probe.json"]
    files += [out / "measurements.yaml", out / f"{MACHINE}.calib.yaml"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_freeze(data: Path, out: Path) -> None:
    """Refuse to go near the held-out values unless everything still matches freeze.json."""
    record = out / "freeze.json"
    if not record.is_file() or json.loads(record.read_text())["sha256"] != frozen(data, out):
        raise SystemExit("freeze first; fit inputs, heldout.csv or calibration differ from freeze")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fit", "freeze", "heldout"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE, help="folder with the collected files")
    args = parser.parse_args(argv)
    data, out = args.data.resolve(), args.out.resolve()
    if synthetic(data) and any(p == HERE or HERE in p.parents for p in (data, out)):
        parser.error("synthetic data must stay outside the experiment folder")
    out.mkdir(exist_ok=True, parents=True)
    calib = out / f"{MACHINE}.calib.yaml"
    record = out / "freeze.json"
    if args.step != "fit" and not calib.is_file():
        parser.error("run `replay.py fit` and `lamport calibrate fit` first")
    if args.step == "freeze":
        if record.exists():
            parser.error(f"already frozen: {record}")
        utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record.write_text(json.dumps({"utc": utc, "sha256": frozen(data, out)}, indent=2) + "\n")
        print(record.read_text())
        return
    if args.step == "heldout":
        check_freeze(data, out)
    split = args.step
    groups = observations(split, data)
    doc = {"points": [point(split, pp, pl, ts, data) for (pp, pl), ts in groups.items()]}
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        corpus = tmp / "fit.yaml" if split == "fit" else out / "heldout.yaml"
        save(corpus, doc)
        points = public.load_corpus(corpus)
        if split == "fit":
            save(out / "measurements.yaml", kit(points, tmp, data))
        else:
            report(points, groups, calib)


if __name__ == "__main__":
    main()
