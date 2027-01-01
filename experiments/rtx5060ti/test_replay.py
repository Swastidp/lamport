"""Offline checks: split, block integrity, freeze gate and recovery of a known synthetic truth.

Adapted from ../rtx4060_laptop/test_replay.py. Needs no GPU. The last test uses the measured files.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import sys

import collect
import kit
import pytest
import replay
import sensitivity
import synth
import yaml
from lamport import _core, public


def test_split_is_disjoint_and_padding_is_constant():
    (fit_p, fit_c), (held_p, held_c) = collect.GRID["fit"], collect.GRID["heldout"]
    assert set(fit_p).isdisjoint(held_p) and set(fit_c).isdisjoint(held_c)
    assert min(fit_p) < min(held_p) and max(held_p) < max(fit_p)
    assert min(fit_c) < min(held_c) and max(held_c) < max(fit_c)
    assert all(p % 256 == 0 for p in fit_p + held_p)
    assert max(fit_p + held_p) + collect.STEPS <= collect.CELLS


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic")
    synth.generate(path, noise=0.0)
    return path


def calibrate(out):
    text = _core.calibrate_fit(str(out / "measurements.yaml"))
    (out / f"{replay.MACHINE}.calib.yaml").write_text(text)


def test_freeze_gate_and_exact_recovery(data, tmp_path):
    args = [str(tmp_path), "--data", str(data)]
    replay.main(["fit", *args])
    calibrate(tmp_path)
    with pytest.raises(SystemExit):
        replay.main(["heldout", *args])  # not frozen
    replay.main(["freeze", *args])
    replay.main(["heldout", *args])
    points = public.load_corpus(tmp_path / "heldout.yaml")
    assert len(points) == 10 and all(
        p.source.url.split("/")[-1].startswith("SYNTH") for p in points
    )
    calib = str(tmp_path / f"{replay.MACHINE}.calib.yaml")
    errors = [abs(replay.predict(calib, p)[1] / p.value - 1) for p in points]
    assert statistics.median(errors) < 1e-4  # noiseless truth is inside the model
    with (tmp_path / "measurements.yaml").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit):
        replay.main(["heldout", *args])  # changed since freeze


def test_synthetic_stays_out_of_the_experiment(data, tmp_path):
    with pytest.raises(ValueError):
        synth.generate(replay.HERE / "x")
    with pytest.raises(SystemExit):
        replay.main(["fit", str(replay.HERE), "--data", str(data)])


@pytest.mark.parametrize("change", ["duplicate", "wrong_count", "throughput"])
def test_rejects_corrupted_block(data, change: str):
    with (data / "fit.csv").open(encoding="ascii") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "1"]
    collect.check_rows(rows, "fit", 1)
    if change == "duplicate":
        rows[1] = rows[0]
    elif change == "wrong_count":
        rows[-1]["n_kv"] = "0"
    else:
        rows[-1]["speed_tg"] = "0"
    with pytest.raises(ValueError):
        collect.check_rows(rows, "fit", 1)


def test_resume_point_and_download_check(data, tmp_path):
    assert kit.first_block(tmp_path) == 1
    for split, keep in (("fit", 3), ("heldout", 2)):
        lines = (data / f"{split}.csv").read_text().splitlines()
        rows = [lines[0]] + [x for x in lines[1:] if int(x.split(",")[0]) <= keep]
        (tmp_path / f"{split}.csv").write_text("\n".join(rows) + "\n")
    assert kit.first_block(tmp_path) == 3
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert kit.valid(empty, {"size": 0, "git_sha1": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"})
    assert not kit.valid(empty, {"size": 0, "sha256": "0" * 64})
    manifest = json.loads((replay.HERE / "downloads.json").read_text())
    for item in manifest["files"]:
        assert item["url"].startswith("https://") and item["size"] >= 0
        assert "sha256" in item or "git_sha1" in item


def test_measurements_carry_the_synthetic_label(data, tmp_path):
    replay.main(["fit", str(tmp_path), "--data", str(data)])
    doc = yaml.safe_load((tmp_path / "measurements.yaml").read_text())
    assert doc["environment"].startswith("SYNTHETIC")


def test_heldout_refuses_a_changed_heldout_csv(data, tmp_path):
    copy, out = tmp_path / "data", tmp_path / "out"
    shutil.copytree(data, copy)
    args = [str(out), "--data", str(copy)]
    replay.main(["fit", *args])
    calibrate(out)
    replay.main(["freeze", *args])
    replay.main(["heldout", *args])
    with (copy / "heldout.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="freeze"):
        replay.main(["heldout", *args])


def test_sensitivity_refuses_without_a_freeze(data, tmp_path, capsys):
    args = [str(tmp_path), "--data", str(data)]
    replay.main(["fit", *args])
    calibrate(tmp_path)
    with pytest.raises(SystemExit, match="freeze"):
        sensitivity.main(args)
    assert "omit block" not in capsys.readouterr().out
    replay.main(["freeze", *args])
    sensitivity.main(args)
    assert capsys.readouterr().out.count("omit block") == collect.BLOCKS


@pytest.mark.parametrize("missing", ["uv", "dll"])
def test_missing_prerequisite_stops_before_any_download(monkeypatch, missing):
    def load(path):
        if missing == "dll":
            raise OSError(path)

    def downloaded(*args):
        raise AssertionError("downloaded")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["kit.py", "--yes"])
    monkeypatch.setattr(kit.shutil, "which", lambda name: None if missing == "uv" else name)
    monkeypatch.setattr(kit.ctypes, "WinDLL", load, raising=False)
    monkeypatch.setattr(kit, "download", downloaded)
    monkeypatch.setattr(kit.urllib.request, "urlopen", downloaded)
    with pytest.raises(SystemExit, match="uv is not" if missing == "uv" else "Redistributable"):
        kit.main()


def test_hashes_after_collection_and_probe_failure_is_logged(data, tmp_path, monkeypatch, capsys):
    """kit.main with the Windows and GPU parts stubbed and every block already collected."""
    results = tmp_path / "results"
    results.mkdir()
    for name in ("fit.csv", "heldout.csv"):
        shutil.copy(data / name, results / name)

    def probe(cmd, stdout, check):
        stdout.write(b"{}\r\n")

    def broken_probe(cmd, stdout, check):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["kit.py"])
    monkeypatch.setattr(kit.os, "environ", dict(kit.os.environ))
    monkeypatch.setattr(kit.ctypes, "windll", type("W", (), {}), raising=False)
    kit.ctypes.windll.kernel32 = type("K", (), {"SetThreadExecutionState": lambda *a: 0})()
    monkeypatch.setattr(kit, "WORK", tmp_path)
    monkeypatch.setattr(kit, "RESULTS", results)
    monkeypatch.setattr(kit, "check_prerequisites", lambda: None)
    monkeypatch.setattr(kit, "download", lambda *a: None)
    monkeypatch.setattr(kit, "setup", lambda files: (tmp_path, tmp_path))
    monkeypatch.setattr(kit, "convert", lambda python: "0" * 64)
    monkeypatch.setattr(collect, "wait_gpu_ready", lambda: None)

    monkeypatch.setattr(kit.subprocess, "run", broken_probe)
    with pytest.raises(subprocess.CalledProcessError):
        kit.main()
    assert (results / "failures.txt").read_text().endswith("Z probe\n")
    assert not (results / "hashes.json").exists()

    monkeypatch.setattr(kit.subprocess, "run", probe)
    capsys.readouterr()
    kit.main()
    printed = capsys.readouterr().out
    assert (results / "probe.json").read_bytes() == b"{}\n"
    assert b"\r" not in (results / "run.json").read_bytes()
    hashes = json.loads((results / "hashes.json").read_text())
    assert hashes == {name: collect.sha256_file(results / name) for name in kit.HASHED}
    assert all(value in printed for value in hashes.values())
    with (results / "heldout.csv").open() as f:
        assert not any(row["t_tg"] in printed for row in csv.DictReader(f))

    with (results / "heldout.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="changed since"):
        kit.record_hashes()


def test_committed_files_reproduce_the_entry(tmp_path):
    here = replay.HERE
    replay.check_freeze(here, here)  # raw data, fit inputs and calibration are the frozen ones
    posted = json.loads((here / "hashes.json").read_text())
    assert posted == {name: collect.sha256_file(here / name) for name in kit.HASHED}
    replay.main(["fit", str(tmp_path)])
    calibrate(tmp_path)
    name = f"{replay.MACHINE}.calib.yaml"
    ours, published = (yaml.safe_load((d / name).read_text()) for d in (tmp_path, here))
    for key in ("c0_s", "c1_s"):
        assert ours[key]["value"] == pytest.approx(published[key]["value"])
    held = replay.observations("heldout")
    points = public.load_corpus(here / "heldout.yaml")
    assert {(p.isl, p.concurrency): p.value for p in points} == {
        key: statistics.median(times) for key, times in held.items()
    }
    errors = [abs(replay.predict(str(here / name), p)[1] / p.value - 1) for p in points]
    assert statistics.median(errors) == pytest.approx(0.0059, abs=1e-4)
