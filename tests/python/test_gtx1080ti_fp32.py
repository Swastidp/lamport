"""The GTX 1080 Ti evidence and its failure cases replay on a CPU."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from lamport import machine

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/gtx1080ti_fp32"
PROFILE = ROOT / "machines/gtx1080ti-fp32-1.yaml"


def run(program: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(program), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )


def test_reproduce_profile_transfer_and_planner() -> None:
    report = machine.check(PROFILE)
    assert report.ok and not report.unsourced
    assert report.machine.data["device"]["tiers"][0]["kv_formats"] == ["fp32"]
    for name, indicator in [
        ("replay", "12 transfer cases 9.50%"),
        ("planner", "contexts 2220 and 2221"),
        ("serial", "llama-3.2-1b 32"),
    ]:
        result = run(DATA / f"{name}.py")
        assert result.returncode == 0, result.stderr
        assert indicator in result.stdout


def copy_inputs(tmp_path: Path) -> Path:
    out = tmp_path / "experiments" / DATA.name
    shutil.copytree(DATA, out)
    (tmp_path / "machines").mkdir()
    shutil.copyfile(PROFILE, tmp_path / "machines" / PROFILE.name)
    for name in ("llama-3.2-1b", "qwen3-0.6b-base"):
        dst = tmp_path / "models" / name
        dst.mkdir(parents=True)
        shutil.copyfile(ROOT / "models" / name / "config.json", dst / "config.json")
    return out


def test_fit_has_no_transfer_dependency(tmp_path: Path) -> None:
    out = copy_inputs(tmp_path)
    for pattern in ("test-*.json", "serial-*.json"):
        for path in out.glob(pattern):
            path.unlink()
    fit = run(out / "replay.py", "--fit-only")
    assert fit.returncode == 0, fit.stderr
    assert "transfer operation" not in fit.stdout


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("operation", "different workload"),
        ("truncated", "timing samples"),
        ("missing", "capacity"),
        ("driver", "device or code mismatch"),
        ("corrupt", "wrong output"),
        ("source", "capture source changed"),
        ("session", "wrong session"),
        ("zero", "timing samples"),
    ],
)
def test_invalid_evidence_fails(tmp_path: Path, fault: str, reason: str) -> None:
    out = copy_inputs(tmp_path)
    target = out / "fit-0.json"
    doc = json.loads(target.read_text(encoding="utf-8"))
    row = doc["rows"][0]
    if fault == "operation":
        row["key"] = "square"
    elif fault == "truncated":
        row["graph_ms"].pop()
    elif fault == "missing":
        doc["device"]["free_bytes"] = 0
    elif fault == "driver":
        doc["device"]["cubin_sha256"] = "0" * 64
    elif fault == "corrupt":
        row["checks"][0][0] += 0.25
    elif fault == "source":
        (out / "kernels.cu").write_text("// changed", encoding="utf-8")
    elif fault == "session":
        doc["phase"] = "test"
    elif fault == "zero":
        row["graph_ms"][0] = 0
    target.write_text(json.dumps(doc), encoding="utf-8")
    result = run(out / "replay.py")
    assert result.returncode != 0 and reason in result.stderr, result.stderr
