"""CPU-only checks of the kit, no network: ``pytest -q experiments/t4x2_ab/test_kit.py``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import check
import gate
import run
from lamport import bench

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[1]


def test_selftest():
    check.selftest()


def test_gate_reproduces_the_frozen_files(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    gate.write("machines/t4x2-pcie-fp16.yaml", tmp_path)
    gate.write_pilot("machines/t4x2-pcie-fp16.yaml", tmp_path)
    frozen = {p.name for g in ("*.vllm.json", "*.plan.json", "config*.json") for p in KIT.glob(g)}
    assert {p.name for p in tmp_path.iterdir()} == frozen
    for name in frozen:
        assert (tmp_path / name).read_bytes() == (KIT / name).read_bytes(), name


def test_the_frozen_schedules_are_the_protocols():
    cfg = json.loads((KIT / "config.json").read_text())
    runs = {k: " ".join(e["run"] for e in v) for k, v in cfg["schedules"].items()}
    assert runs["A"] == "prime_primary aa1 p1 p2 p3 p4 aa2 p5 p6 p7 p8 aa3"
    assert runs["B"] == "prime_secondary prime_boundary aa1 s1 s2 s3 s4 b1 b2 b3 b4 aa2"
    assert runs["D"] == (
        "prime_primary aa1 d1 k_frontend_f k_budget_f k_solo_f "
        "k_solo_r k_budget_r k_frontend_r d2 aa2"
    )
    assert cfg["schedules"]["A"] == cfg["schedules"]["C"]
    counted = {(e["concurrency"], e["requests"]) for v in cfg["schedules"].values() for e in v}
    assert counted == {(256, 1280), (128, 640), (8, 320)}
    for v in cfg["schedules"].values():
        assert [e["seed"] for e in v] == list(range(gate.SEED, gate.SEED + len(v)))


def test_kernel_limits(tmp_path):
    for mode, hours in {"A": 11, "B": 11, "C": 11, "D": 9}.items():
        env = {**os.environ, "BUILD_DIR": str(tmp_path / mode)}
        build = [str(KIT / "push.sh"), mode, "build"]
        subprocess.run(build, env=env, check=True, capture_output=True)
        assert f"TIMEOUT = {hours * 3600}\n" in (tmp_path / mode / "kernel.py").read_text(), mode


def test_calibration_copy_differs_only_in_the_machine():
    theirs = (ROOT / "experiments/t4_colab_ab/t4-fp16-1.vllm.calib.yaml").read_text()
    ours = (KIT / gate.CALIB).read_text()
    assert ours == theirs.replace('"machine": "t4-fp16-1"', '"machine": "t4x2-pcie-fp16"')


def assert_baseline_is_default(out: Path):
    """In every published result the baseline arm ran the engine default's arguments."""
    cfg = json.loads((out / "config.json").read_text())
    for e in cfg["schedules"][cfg["session"]]:
        path = out / f"{e['run']}.json"
        if not path.is_file():
            continue
        default = json.loads((out / f"{e['baseline']}.vllm.json").read_text())
        assert e["baseline"].endswith(".default"), e
        assert json.loads(path.read_text())["baseline"]["launch"]["args"] == default["args"], path


def test_published_arms_are_right(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BOOTSTRAP", 50)
    cfg = check.fake_session(tmp_path, "A")
    assert_baseline_is_default(tmp_path)
    for e in cfg["schedules"]["A"]:
        if e["kind"] != "pair":
            continue
        published = tmp_path / f"{e['run']}.json"
        raw = (tmp_path / "raw" / f"{e['run']}.json").read_bytes()
        assert (published.read_bytes() == raw) == (e["order"] == "F"), e
        doc = json.loads(published.read_text())
        ratio = doc["comparison"]["metrics"]["output_tok_s"]["ratio"]
        assert ratio > 1.1, (e, ratio)  # the fake plan is faster in both launch orders
        score = subprocess.run(
            [sys.executable, str(check.SCORER), "bench", str(published)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"plan / default: {ratio:.3f}" in score.stdout, score.stdout


def test_committed_sessions_have_the_arms_right():
    for config in KIT.glob("sessions/**/config.json"):
        assert_baseline_is_default(config.parent)


def test_launch_order_swaps_arms():
    e = {"baseline": "x.default", "plan": "x.plan", "order": "F"}
    assert run.launch_order(e) == ("x.default.vllm.json", "x.plan.vllm.json")
    assert run.launch_order({**e, "order": "R"}) == ("x.plan.vllm.json", "x.default.vllm.json")


def test_bench_argv_launches_the_second_file_as_plan(monkeypatch):
    monkeypatch.setattr(run, "OUT", Path("o"))
    entry = {
        "run": "p2",
        "order": "R",
        "baseline": "x.default",
        "plan": "x.plan",
        "concurrency": 4,
        "requests": 40,
        "seed": 7,
    }
    argv = [
        str(a)
        for a in run.bench_argv(entry, {"model": "m", "prompt_tokens": 3, "output_tokens": 1})
    ]
    assert argv[3] == "o/x.default.vllm.json", argv  # bench ab's "plan": runs second
    assert argv[argv.index("--baseline") + 1] == "o/x.plan.vllm.json", argv  # runs first
    assert argv[argv.index("--requests") + 1] == "40" and argv[argv.index("--seed") + 1] == "7"


def test_arm_of_follows_the_logs(tmp_path):
    assert run.arm_of(tmp_path, "p2", "R") == ""
    (tmp_path / "p2.baseline.0.log").touch()
    assert run.arm_of(tmp_path, "p2", "R") == "plan"  # order R runs the plan first
    assert run.arm_of(tmp_path, "p2", "F") == "baseline"
    (tmp_path / "p2.plan.0.log").touch()
    assert run.arm_of(tmp_path, "p2", "R") == "baseline"
    assert check.slot_of("plan", "R") == "baseline" and check.slot_of("plan", "F") == "plan"


def test_parse_metrics():
    text = """# HELP vllm:num_requests_running Number of requests
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 2.0
vllm:num_requests_waiting{engine="0",model_name="m with } brace"} 1.0
vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 9.0
vllm:kv_cache_usage_perc{engine="0"} 0.25
vllm:kv_cache_usage_perc{engine="1"} 0.75
vllm:num_preemptions_total{engine="0"} 4.0
vllm:generation_tokens_total{engine="0"} 1.5e+03
vllm:generation_tokens_created{engine="0"} 1.7e+09
vllm:prefix_cache_queries_total 10
vllm:request_queue_time_seconds_sum{engine="0"} 0.5
vllm:request_queue_time_seconds_count{engine="0"} 2.0
vllm:request_queue_time_seconds_bucket{le="1.0"} 2.0
vllm:prompt_tokens_cached_total 99
"""
    got = run.parse_metrics(text)
    assert got == {
        "running": 5,
        "waiting": 1,
        "kv_usage": 0.75,
        "preemptions": 4,
        "prompt_tokens": None,
        "generation_tokens": 1500,
        "prefix_hits": None,
        "prefix_queries": 10,
        "queue_sum_s": 0.5,
        "queue_count": 2,
    }


def fake_proc(root: Path, procs: dict, cpu: str = "cpu 100 0 100 700 100 0 0 0 0 0") -> Path:
    """``procs``: pid -> (command line, utime, stime, ppid)."""
    root.mkdir(exist_ok=True)
    (root / "stat").write_text(cpu + "\ncpu0 1 2 3 4\n")
    (root / "meminfo").write_text("x")
    for pid, (cmd, utime, stime, ppid) in procs.items():
        (root / str(pid)).mkdir(exist_ok=True)
        (root / str(pid) / "cmdline").write_bytes(cmd.replace(" ", "\0").encode() + b"\0")
        fields = ["S", str(ppid), *["0"] * 9, str(utime), str(stime), *["0"] * 5]
        (root / str(pid) / "stat").write_text(f"{pid} (a) name) " + " ".join(fields) + "\n")
    return root


PROCS = {
    1: ("python kernel.py", 5, 5, 0),
    2: ("/tmp/venv/bin/python /tmp/venv/bin/lamport bench ab x.json --engine-bin vllm", 10, 0, 1),
    3: ("/tmp/venv/bin/python /tmp/venv/bin/vllm serve m --port 8000", 20, 10, 2),
    4: ("VLLM::EngineCore", 300, 0, 3),
    5: ("VLLM::Worker_TP0", 100, 0, 4),
    6: ("/tmp/venv/bin/python -c from multiprocessing.spawn import spawn_main", 1, 0, 3),
}


def test_cpu_seconds_per_group(tmp_path):
    first = run.cpu_snapshot(fake_proc(tmp_path / "a", PROCS))
    later = {**PROCS, 4: ("VLLM::EngineCore", 500, 100, 3), 7: ("nvidia-smi", 50, 0, 1)}
    second = run.cpu_snapshot(fake_proc(tmp_path / "b", later, "cpu 400 0 200 900 100 0 0 0 0 0"))
    busy, secs = run.cpu_delta(first, second, hz=100)
    assert busy == 400 / 600
    assert secs == {"api_server": 0, "engine": 3.0, "client": 0, "engine_other": 0, "rest": 0.5}
    assert [run.group_of(PROCS[p][0]) for p in range(1, 7)] == [
        "rest",
        "client",
        "api_server",
        "engine",
        "engine",
        "engine_other",
    ]


def test_leftovers_spare_ourselves_and_ancestors(tmp_path):
    root = fake_proc(tmp_path / "p", PROCS)
    assert run.leftovers(root, own=1) == [2, 3, 4, 5, 6]
    assert run.leftovers(root, own=3) == [4, 5, 6]  # 3 and its parents 2, 1 are us


def test_a_guard_never_only_warns():
    assert run.dirty([0, 3], []) == ""
    assert "cannot read" in run.dirty(None, []) and "cannot read" in run.dirty([0], [])
    assert "GPU memory" in run.dirty([0, 9000], []) and "leftover" in run.dirty([0, 0], [4])
    killed = []
    states = iter([("busy", [41]), ("", [])])
    assert run.wait_clean(
        lambda: next(states), lambda p, _: killed.append(p), sleep=lambda _: None
    ) == "" and killed == [41]
    why = run.wait_clean(lambda: ("still busy", []), limit=0.05, sleep=time.sleep)
    assert why == "still busy"


def test_timeout_kills_the_whole_process_group(tmp_path):
    pidfile = tmp_path / "child"
    code = (
        "import subprocess, sys, time, pathlib\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(c.pid))\n"
        "time.sleep(60)\n"
    )
    t = time.monotonic()
    status, reason = run.run_limited([sys.executable, "-c", code, pidfile], 3, grace=2)
    assert status == "timeout" and "killed" in reason and time.monotonic() - t < 20
    child = int(pidfile.read_text())
    for _ in range(100):  # until the orphan is reaped
        try:
            os.kill(child, 0)
        except OSError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"child {child} is still alive")
    assert run.run_limited([sys.executable, "-c", ""], 30) == ("ok", "")
    assert run.run_limited([sys.executable, "-c", "raise SystemExit(2)"], 30) == (
        "failed",
        "exit status 2",
    )


def test_deadline():
    assert run.enough_time(run.SHORTEST_RUN, 0) and not run.enough_time(run.SHORTEST_RUN - 1, 0)
    assert run.enough_time(1300, 1000) and not run.enough_time(1299, 1000)


def test_a_session_guards_records_and_publishes(tmp_path, monkeypatch):
    """``run.session`` itself, with the GPU, the engine and the downloads faked."""
    cfg = check.fake_config("B")
    del cfg["session"]
    stems = {e[r] for e in cfg["schedules"]["B"] for r in ("baseline", "plan")}
    files = {f"{s}.vllm.json": json.dumps(check.fake_launch(s)) for s in stems}
    files["config.json"] = json.dumps(cfg)
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "RAW", tmp_path / "raw")
    monkeypatch.setattr(run, "TRITON_CACHE", tmp_path / "triton")
    monkeypatch.setattr(run, "FILES", files, raising=False)
    monkeypatch.setattr(run, "MODE", "B", raising=False)
    monkeypatch.setattr(run, "TIMEOUT", 2 * run.RUN_TIMEOUT, raising=False)
    monkeypatch.setattr(run, "setup", lambda models: (tmp_path / "raw").mkdir())
    monkeypatch.setattr(run, "capture", lambda *a, **k: "unavailable\n")
    guard = iter(["", "", "GPU memory in use"])  # the third run is aa1
    monkeypatch.setattr(run, "wait_clean", lambda: next(guard, ""))
    ran = []

    def fake_limited(argv, timeout, cwd=None):
        ran.append((Path(str(argv[-1])).stem, timeout))
        return ("timeout", "killed") if len(ran) == 3 else ("failed", "exit status 2")

    monkeypatch.setattr(run, "run_limited", fake_limited)
    run.session("config.json")
    assert ran[0] == ("prime_secondary", run.RUN_TIMEOUT), ran
    assert [name for name, _ in ran[1:3]] == ["prime_boundary", "s1"], ran
    status = {
        e["run"]: json.loads((tmp_path / f"{e['run']}.run.json").read_text())["status"]
        for e in cfg["schedules"]["B"]
    }
    assert status["aa1"] == "guard" and status["s1"] == "timeout", status
    assert "aa1" not in [name for name, _ in ran], ran  # never measured on a dirty machine
    assert json.loads((tmp_path / "s1.run.json").read_text())["reason"].endswith("per-run limit")
    monkeypatch.setattr(run, "run_limited", lambda *a, **k: ("timeout", "killed"))
    entry = cfg["schedules"]["B"][0]
    rec = run.one_run(entry, cfg["points"]["secondary"], SimpleNamespace(), 100)
    assert rec["reason"] == "killed, the kernel time left", rec
    assert json.loads((tmp_path / "not-started.json").read_text()) == []
    assert json.loads((tmp_path / "config.json").read_text())["session"] == "B"
    assert (tmp_path / "gpu-log.csv").read_text().startswith("time,index,temperature.gpu")

    monkeypatch.setattr(run, "TIMEOUT", 0)  # no time left: nothing starts
    monkeypatch.setattr(run, "setup", lambda models: None)
    run.session("config.json")
    assert json.loads((tmp_path / "not-started.json").read_text())[0] == "prime_secondary"


def test_the_runners_telemetry_is_what_check_reads(tmp_path, monkeypatch):
    class Metrics(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'vllm:num_requests_running{engine="0"} 2.0\n')

    server = HTTPServer(("127.0.0.1", 0), Metrics)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    first, second = (
        run.cpu_snapshot(fake_proc(tmp_path / "a", PROCS)),
        run.cpu_snapshot(fake_proc(tmp_path / "b", PROCS, "cpu 400 0 200 900 100 0 0 0 0 0")),
    )
    snapshots = iter([first, second])
    smi = "0, 45, 1500, 60.5, 9000, 90, 0x4\n1, 44, 1500, 61.0, 9000, 70, 0x4\n"
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "PORTS", (server.server_port,))
    monkeypatch.setattr(run, "capture", lambda *a, **k: smi)
    monkeypatch.setattr(run, "cpu_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    t = run.Telemetry()
    for now in (10, 12):
        for sample in ("gpu", "cpu", "metrics"):
            t.attempt(sample, now, "p1", "plan")
    server.shutdown()
    assert not t.errors, t.errors
    got = check.telemetry(tmp_path)[("p1", "plan")]
    assert got["window"] == "under load" and got["peak_running"] == 2, got
    assert got["gpu_util"] == {"0": 90, "1": 70} and got["cpu_busy"] == round(400 / 600, 4), got
    assert set(got["cpu_s"]) == set(run.GROUPS), got
    assert "GPU 1: 2 samples, 44-44 C" in check.gpu_summary(tmp_path / "gpu-log.csv")
