"""CPU-only integrity checks for a single resident batch. No model weights needed."""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import decode_replay as replay
import pytest
import yaml
from lamport import _core, public
from m4_grid import BLOCKS, BOUNDARY, FIT, GRIDS, PRIMARY, STARTS, STEPS, order


def test_heldout_both_axes():
    assert (len(FIT), len(PRIMARY), len(BOUNDARY)) == (6, 12, 2)
    assert set(FIT).isdisjoint(GRIDS["test"])
    assert set(PRIMARY).isdisjoint(BOUNDARY)
    for axis in (0, 1):
        assert {s[axis] for s in FIT}.isdisjoint(s[axis] for s in PRIMARY)
    for split, shapes in GRIDS.items():
        assert all(n % 256 and n % 256 + STEPS <= 256 for b, n in shapes)
        for i in range(STARTS):
            for j in range(BLOCKS):
                assert sorted(order(split, i, j)) == sorted(shapes)


def test_no_evaluation_files_needed_for_fit(tmp_path: Path):
    for i in range(STARTS):
        shutil.copy(replay.HERE / f"fit-{i}.jsonl", tmp_path)
    doc = replay.kit(tmp_path)
    assert len(doc["steps"]) == 6
    f = tmp_path / "measurements.yaml"
    replay.save(f, doc)
    actual = yaml.safe_load(_core.calibrate_fit(str(f)))
    frozen = yaml.safe_load((replay.HERE / replay.CALIB).read_text())
    assert actual["machine"] == frozen["machine"]
    for key in ("c0_s", "c1_s"):
        assert actual[key]["n"] == 6
        assert actual[key] == pytest.approx(frozen[key], rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("fault", ["time", "precision", "incomplete", "repeat", "step", "alloc"])
def test_reject_corruption(tmp_path: Path, fault: str):
    rows = [json.loads(r) for r in (replay.HERE / "fit-0.jsonl").read_text().splitlines()]
    if fault == "time":
        rows[1]["ns"] = 0
    elif fault == "precision":
        rows[0]["weights"] = "changed"
    elif fault == "incomplete":
        rows.pop()
    elif fault == "repeat":
        rows[1] = rows[2]
    elif fault == "step":
        rows[1]["steps"] = 1
    else:
        rows[1]["capacity"] += 256
    (tmp_path / "fit-0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        replay.read_start(tmp_path, "fit", 0)


def test_independent_units_and_counts():
    for split, shapes in GRIDS.items():
        groups, _ = replay.collect(replay.HERE, split)
        raw = {shape: [] for shape in shapes}
        for start in range(STARTS):
            path = replay.HERE / f"{split}-{start}.jsonl"
            for row in path.read_text().splitlines()[1:]:
                r = json.loads(row)
                raw[r["batch"], r["length"]].append(r["ns"])
        for shape, ns in raw.items():
            assert len(ns) == 9
            assert statistics.median(groups[shape]) == pytest.approx(
                statistics.median(ns) / 64 / 1e9, rel=1e-12
            )
        for drop in range(STARTS):
            smaller, _ = replay.collect(replay.HERE, split, drop)
            for shape, ts in groups.items():
                assert smaller[shape] == ts[: drop * 3] + ts[(drop + 1) * 3 :]


def test_exact_scored_sets():
    groups, _ = replay.collect(replay.HERE, "test")
    for file, grid in (("heldout.yaml", PRIMARY), ("all-test.yaml", PRIMARY + BOUNDARY)):
        points = public.load_corpus(replay.HERE / file)
        assert [(p.concurrency, p.isl) for p in points] == list(grid)
        for p in points:
            assert p.machine == replay.MACHINE and p.model == replay.MODEL
            assert p.metric == "tpot" and p.statistic == "median"
            assert p.osl == 65 and p.engine == "mlx-lm"
            assert p.single_batch and p.weight_format == p.kv_format == "bf16"
            assert p.tp == p.pp == p.dp == 1
            assert p.value == statistics.median(groups[p.concurrency, p.isl])
            assert replay.predict(None, p)[0] > 0


def test_frozen_scores_and_load_path():
    from check_slope import slopes

    (slope, orig), (alternative, reduced) = slopes()
    assert 0 < alternative < slope and 0 < reduced < orig
    scores = []
    for p in public.load_corpus(replay.HERE / "all-test.yaml"):
        device, base = replay.predict(None, p)
        fitted = replay.predict(replay.HERE / replay.CALIB, p)[1]
        assert fitted == pytest.approx(device + p.concurrency * slope, rel=1e-10)
        scores.append((abs(base / p.value - 1), abs(fitted / p.value - 1)))
    for n, expected in ((12, 4.8), (14, 4.7)):
        base, fitted = zip(*scores[:n], strict=True)
        assert round(100 * statistics.median(base), 1) == 11.0
        assert round(100 * statistics.median(fitted), 1) == expected


def test_omissions(tmp_path: Path):
    import stability

    results = list(stability.compare(tmp_path))
    assert len(results) == (1 + STARTS) ** 2
    assert len({r[:2] for r in results}) == len(results)
    for r in results:
        if r[0] is None:
            assert r[2:4] == results[0][2:4]
    assert len(list(stability.restart_table())) == STARTS
    defaults = list(stability.default_errors())
    assert len(defaults) == 1 + STARTS
    assert min(r[4] for r in results) < defaults[0] < max(r[4] for r in results)
