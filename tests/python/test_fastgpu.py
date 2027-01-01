"""Offline validation of FastGPU measurements and the two planner comparisons."""

import csv
import io
import math
import runpy
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import yaml
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments/public_calibration"
SOURCE = runpy.run_path(str(EXPERIMENT / "fastgpu_source.py"))
CORPUS = ROOT / "calibrations/public/corpus/fastgpu-test.yaml"


def test_audit_uses_timer_precision_and_client_cap() -> None:
    audit = SOURCE["audit"]
    # At C=1 the timer sends five requests. Rounded duration times rate need
    # not equal 2560, and the two sample medians need not sum to mean latency.
    load = dict(
        users=1,
        requests=5,
        failed=0,
        in_tokens=5120,
        out_tokens=2560,
        seconds=11.13,
        out_tok_s=230.1,
        ttft_ms=63,
        ms_per_token=4.22,
    )
    audit(load)
    with pytest.raises(ValueError, match="incomplete"):
        audit(dict(load, failed=1))
    with pytest.raises(ValueError, match="totals"):
        audit(dict(load, out_tokens=2559))
    with pytest.raises(ValueError, match="duration"):
        audit(dict(load, seconds=11.14))
    with pytest.raises(ValueError, match="client time"):
        audit(dict(load, ms_per_token=8.0))
    with pytest.raises(ValueError, match="invalid"):
        audit(dict(load, ttft_ms=math.nan))


def test_every_load_has_one_consistent_triplet() -> None:
    data = yaml.safe_load(CORPUS.read_text())
    assert data["audit"] == {
        "note": 25,
        "error": 3,
        "skipped": 4,
        "finished": 2,
        "mapped_loads": 41,
        "unmapped_model": 11,
        "unmapped_machine": 43,
    }
    points = public.load_corpus(CORPUS)
    assert Counter(p.machine for p in points) == {
        "a100x8-nvlink": 45,
        "h100x8-nvlink": 48,
        "rtx4090x4": 30,
    }
    groups: dict[tuple[str, str, int], list[public.Point]] = defaultdict(list)
    for p in points:
        assert (p.engine, p.engine_version) == ("vllm", "0.36.0rc1.dev845+g22b45754a")
        assert (p.isl, p.osl, p.tp, p.pp, p.dp) == (1024, 512, 1, 1, 1)
        assert not p.single_batch and not p.expert_parallel
        assert p.source.evidence == "raw-file" and SOURCE["REV"] in p.source.url
        assert p.statistic == ("mean" if p.metric == "throughput" else "median")
        assert p.concurrency in SOURCE["REQUESTS"]
        groups[p.machine, p.model, p.concurrency].append(p)
    assert len(groups) == 41
    for group in groups.values():
        assert sorted(p.metric for p in group) == ["throughput", "tpot", "ttft"]
        assert (
            len({(p.source, p.notes, p.weight_format, p.kv_format, p.expert_format) for p in group})
            == 1
        )
    first = {p.metric: p.value for p in groups["a100x8-nvlink", "gpt-oss-20b", 1]}
    assert first == pytest.approx({"ttft": 0.063, "tpot": 0.00422, "throughput": 230.1})


def test_comparison_keeps_unschedulable_static_batches() -> None:
    command = [sys.executable, str(EXPERIMENT / "fastgpu.py")]
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    points = {p.id: p for p in public.load_corpus(CORPUS)}
    assert len(rows) == 2 * len(points)
    assert {(row["id"], row["method"]) for row in rows} == {
        (pid, method) for pid in points for method in ("simulation", "static")
    }
    for row in rows:
        assert float(row["observed"]) == points[row["id"]].value
        if row["method"] == "simulation":
            assert min(float(row["stock"]), float(row["calibrated"])) > 0
    assert sum(r["model_in_fit"] == "False" for r in rows) == 2 * 3 * 30
    assert "simulation tpot all 41/41" in result.stderr
    assert "static tpot all 35/41" in result.stderr
    assert "simulation tpot static_miss 6/6" in result.stderr
