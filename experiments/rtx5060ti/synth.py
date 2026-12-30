"""SYNTHETIC DATA ONLY. Nothing here is a measurement of any GPU.

Makes fake kit output from Lamport's cost model plus noise, to test the pipeline offline.
`synth.py OUT` writes one fake run into OUT (never inside this folder).
`synth.py --study` prints the held-out error expected under several disturbances.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
import tempfile
from pathlib import Path

import numpy as np
import replay
from collect import BLOCKS, FIELDS, GRID, STEPS, design
from lamport import _core, public

# Invented truth, loosely scaled from ../rtx4060_laptop's fit (230 GB/s of 256, 0.66 ms,
# 0.31 ms per sequence). The real card decides the real values.
TRUE_BW, TRUE_C0, TRUE_C1 = 400e9, 0.5e-3, 0.2e-3
KV_BYTES = 28 * 2 * 8 * 128 * 2  # per cached token: layers, K and V, KV heads, width, f16
PLAN = json.dumps({
    "tp": 1, "pp": 1, "dp": 1, "weight_format": "fp16", "kv_format": "fp16",
    "act_format": "bf16", "default_placement": {"gddr": 1.0},
    "placement": {"kv": {"gddr": 1.0}},
})  # fmt: skip


def true_model(tmp: Path):
    doc = {
        "machine": replay.MACHINE,
        "environment": "SYNTHETIC",
        "bandwidth": [{"tier": "gddr", "bytes": TRUE_BW, "seconds": 1.0} for _ in range(2)],
    }
    replay.save(tmp / "true.yaml", doc)
    (tmp / "true.calib.yaml").write_text(_core.calibrate_fit(str(tmp / "true.yaml")))
    return _core.CostModel(
        str(replay.CONFIG), str(replay.MACHINE_PATH), "{}", str(tmp / "true.calib.yaml")
    )


def generate(out: Path, noise=0.01, shape_noise=0.0, kv_ratio=1.0, seed=1) -> None:
    """noise: per launch. shape_noise: per (batch, prompt), same in every block, so repeats
    cannot remove it. kv_ratio: KV read rate as a share of the probed rate."""
    out = out.resolve()
    if out == replay.HERE or replay.HERE in out.parents:
        raise ValueError("synthetic data must stay outside the experiment folder")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as directory:
        model = true_model(Path(directory))
        for split in GRID:
            shape = {}
            with (out / f"{split}.csv").open("w", encoding="ascii", newline="") as f:
                writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
                writer.writeheader()
                for block in range(1, BLOCKS + 1):
                    prompts, batches = design(split, block)
                    for pp, pl in ((pp, pl) for pp in prompts for pl in batches):
                        ctx = 256 * math.ceil((pp + STEPS) / 256)  # llama.cpp's padding
                        state = json.dumps({"contexts": [ctx] * pl})
                        step = json.loads(model.step(PLAN, state))["stage_times"][0]
                        step += (1 / kv_ratio - 1) * pl * ctx * KV_BYTES / TRUE_BW
                        step += TRUE_C0 + TRUE_C1 * pl
                        step *= shape.setdefault((pp, pl), 1 + shape_noise * rng.standard_normal())
                        tg = step * STEPS * (1 + noise * rng.standard_normal())
                        pre = pl * pp / 30000
                        writer.writerow(dict(zip(FIELDS, [
                            block, pp, STEPS, pl, pl * (pp + STEPS), pre, pl * pp / pre, tg,
                            pl * STEPS / tg, pre + tg, pl * (pp + STEPS) / (pre + tg),
                        ], strict=True)))  # fmt: skip
    reads = {
        str(mib): [
            1000 * mib * 1024**2 / TRUE_BW * (1 + noise * rng.standard_normal()) for _ in range(11)
        ]
        for mib in (144, 288, 432)
    }
    probe = {"synthetic": True, "read_mib_ms": reads}
    (out / "probe.json").write_text(json.dumps(probe, indent=2), encoding="ascii")
    (out / "telemetry.csv").write_text("utc\n2000-01-01T00:00:00Z\n", encoding="ascii")


def score(data: Path, tmp: Path) -> float:
    """Median held-out error through the same fit path as a real run."""
    groups = {split: replay.observations(split, data) for split in GRID}
    points = {}
    for split, group in groups.items():
        rows = [replay.point(split, pp, pl, ts, data) for (pp, pl), ts in group.items()]
        replay.save(tmp / f"{split}.yaml", {"points": rows})
        points[split] = public.load_corpus(tmp / f"{split}.yaml")
    replay.save(tmp / "m.yaml", replay.kit(points["fit"], tmp, data))
    (tmp / "c.calib.yaml").write_text(_core.calibrate_fit(str(tmp / "m.yaml")))
    return stats.median(
        abs(replay.predict(str(tmp / "c.calib.yaml"), p)[1] / p.value - 1)
        for p in points["heldout"]
    )


def study(seeds: int) -> None:
    cases = [
        ("noise 1% per launch", {"noise": 0.01}),
        ("noise 2% per launch", {"noise": 0.02}),
        ("noise 1% + shape misfit 0.5%", {"noise": 0.01, "shape_noise": 0.005}),
        ("noise 1% + shape misfit 1%", {"noise": 0.01, "shape_noise": 0.01}),
        ("noise 1% + shape misfit 2%", {"noise": 0.01, "shape_noise": 0.02}),
        ("noise 1% + KV reads at 90% of probe", {"noise": 0.01, "kv_ratio": 0.9}),
    ]
    print(f"SYNTHETIC: held-out median error over {seeds} fake runs")
    print(f"{'case':38} {'median':>7} {'90th pct':>9} {'below 0.9%':>11}")
    for name, kwargs in cases:
        errors = []
        for seed in range(seeds):
            with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as tmp:
                generate(Path(data), seed=seed, **kwargs)
                errors.append(score(Path(data), Path(tmp)))
        below = sum(e < 0.009 for e in errors) / seeds
        print(f"{name:38} {np.median(errors):7.2%} {np.quantile(errors, 0.9):9.2%} {below:11.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--shape-noise", type=float, default=0.0)
    parser.add_argument("--kv-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--study", action="store_true")
    parser.add_argument("--seeds", type=int, default=200)
    args = parser.parse_args()
    if args.study:
        study(args.seeds)
    elif args.out:
        generate(args.out, args.noise, args.shape_noise, args.kv_ratio, args.seed)
        print(f"wrote SYNTHETIC files to {args.out}")
    else:
        parser.error("give an output folder or --study")


if __name__ == "__main__":
    main()
