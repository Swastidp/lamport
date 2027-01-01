"""Runner for the Kaggle 2x T4 A/B (PROTOCOL.md). ``push.sh`` prepends ``MODE``, ``TIMEOUT``
(the kernel's, seconds) and ``FILES`` (launch files, configs, linkprobe.py, publish.py) and
pushes this as a private script notebook. Standard library only outside the venv.

link:    install and measure the link only.
pilot:   the whole pipeline on a 0.6B model. Nothing it times is a result.
A to D:  the pre-registered sessions.
"""

import contextlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

T0 = time.monotonic()
OUT = Path("/kaggle/working/out")
RAW = OUT / "raw"  # bench ab's untouched output and the engine logs, arms in launch order
VENV = Path("/tmp/venv")
MODELS = Path("/tmp/m")  # engines and clients run here, so the Hugging Face id is a local dir
TRITON_CACHE = Path("/tmp/triton")
VLLM = "0.34.0"  # the version Lamport's engine profile is verified against
WHEEL = (
    "https://github.com/inferphysics/lamport/releases/download/v0.5.0/"
    "lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl"
)
EXCLUDE_NEWER = "2027-01-01T14:30:00Z"  # just before the pilot installed: same packages after it
REVISIONS = {  # models/README.md
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "HuggingFaceTB/SmolLM3-3B": "fcdab600285a1a9288ed2b08a38e2499bb9cca79",
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
}
RUN_TIMEOUT = 75 * 60  # one bench ab, both arms
MARGIN = 300  # seconds kept back so Kaggle saves the output
SHORTEST_RUN = 300  # never start a run with less time than this left
GPU_FREE_MIB = 500  # a card with more than this in use is not empty
GPU_FIELDS = (
    "index,temperature.gpu,clocks.gr,power.draw,memory.used,utilization.gpu,"
    "clocks_throttle_reasons.active"
)
PORTS = (8000, 8001)  # bench ab's replicas
METRICS = {  # column -> vLLM 0.34.0 metric, counters without their _total suffix
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
    "preemptions": "vllm:num_preemptions",
    "prompt_tokens": "vllm:prompt_tokens",
    "generation_tokens": "vllm:generation_tokens",
    "prefix_hits": "vllm:prefix_cache_hits",
    "prefix_queries": "vllm:prefix_cache_queries",
    "queue_sum_s": "vllm:request_queue_time_seconds_sum",
    "queue_count": "vllm:request_queue_time_seconds_count",
}
GROUPS = ("api_server", "engine", "client", "engine_other", "rest")
MARKERS = (
    "Triton",
    "attention backend",
    "float16",
    "CustomAllreduce",
    "custom all reduce",
    "KV cache",
    "tensor_parallel_size",
    "Error",
)


def sh(*argv, **kw):
    print("$", *argv, flush=True)
    return subprocess.run([str(a) for a in argv], check=True, **kw)


def capture(*argv, timeout=120):
    """A command's output, or why there is none."""
    try:
        return subprocess.run(
            [str(a) for a in argv], capture_output=True, text=True, check=False, timeout=timeout
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {e}\n"


def read(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def setup(models):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, text in FILES.items():  # noqa: F821 (prepended by push.sh)
        (OUT / name).write_text(text)
    gpus = capture(
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
        "--format=csv",
    )
    print(gpus, capture("nvidia-smi", "topo", "-m"), flush=True)
    if gpus.count("Tesla T4") != 2:
        sys.exit("needs exactly two Tesla T4")
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    sh(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", VENV)
    sh(
        sys.executable,
        "-m",
        "uv",
        "pip",
        "install",
        "-q",
        "--python",
        VENV / "bin/python",
        "--exclude-newer",
        EXCLUDE_NEWER,
        f"vllm=={VLLM}",
        WHEEL,
    )
    for model in models:
        sh(
            VENV / "bin/python",
            "-c",
            "import sys; from huggingface_hub import snapshot_download as d; "
            "d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])",
            model,
            REVISIONS[model],
            MODELS / model,
        )
    versions = (
        "import torch, vllm, lamport; print('torch', torch.__version__, "
        "'cuda', torch.version.cuda, 'vllm', vllm.__version__, "
        "'lamport', lamport.__version__)"
    )
    env = capture(VENV / "bin/python", "-c", versions)
    env += capture(VENV / "bin/python", "-V") + gpus + capture("uname", "-r")
    print(env, flush=True)
    (OUT / "env.txt").write_text(env)
    (OUT / "host.json").write_text(json.dumps(host_info(), indent=1) + "\n")
    (OUT / "nvidia-smi-q.txt").write_text(capture("nvidia-smi", "-q"))
    sh(VENV / "bin/torchrun", "--nproc_per_node=2", OUT / "linkprobe.py", OUT / "link.json")


def host_info():
    disk = {}
    for path in ("/tmp", "/kaggle/working"):
        if os.path.isdir(path):
            disk[path] = shutil.disk_usage(path).free
    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "nproc": os.cpu_count(),
        "cpus_usable": len(affinity(0)) if affinity else None,
        "cpu_max": read("/sys/fs/cgroup/cpu.max").strip() or None,  # cgroup v2 CPU quota
        "meminfo": [
            s
            for s in read("/proc/meminfo").splitlines()
            if s.startswith(("MemTotal", "MemAvailable"))
        ],
        "disk_free_bytes": disk,
        "kernel": platform.release(),
        "lscpu": capture("lscpu"),
        "freeze": capture(
            sys.executable, "-m", "uv", "pip", "freeze", "--python", VENV / "bin/python"
        ),
    }


# ------------------------------------------------------------------------- processes, telemetry


def processes(root="/proc"):
    """{pid: (command line, CPU ticks, parent pid)} from ``/proc``."""
    out = {}
    for d in Path(root).iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
            out[int(d.name)] = (cmd.strip(), int(fields[11]) + int(fields[12]), int(fields[1]))
        except (OSError, ValueError, IndexError):  # it exited while being read
            continue
    return out


def group_of(cmd):
    if "lamport" in cmd and " bench " in cmd:
        return "client"
    if "EngineCore" in cmd or "VLLM::Worker" in cmd:
        return "engine"
    if "ApiServer" in cmd or "APIServer" in cmd or ("vllm" in cmd and " serve " in cmd):
        return "api_server"
    if "VLLM::" in cmd or f"{VENV}/" in cmd:
        return "engine_other"
    return "rest"


def cpu_snapshot(root="/proc"):
    """(busy ticks, total ticks, {pid: (group, ticks)})."""
    ticks = [int(x) for x in (Path(root) / "stat").read_text().split("\n")[0].split()[1:9]]
    busy = sum(ticks) - ticks[3] - ticks[4]  # all but idle and iowait
    return busy, sum(ticks), {p: (group_of(c), t) for p, (c, t, _) in processes(root).items()}


def cpu_delta(prev, cur, hz):
    """(busy share, {group: CPU seconds}) between two snapshots."""
    total = cur[1] - prev[1]
    secs = dict.fromkeys(GROUPS, 0.0)
    for pid, (group, ticks) in cur[2].items():
        secs[group] += max(0, ticks - prev[2].get(pid, (group, 0))[1]) / hz
    return (cur[0] - prev[0]) / total if total > 0 else 0.0, secs


def parse_metrics(text):
    """A ``/metrics`` page's values for ``METRICS``, summed over engines (KV use: the highest);
    None for a metric the page does not have."""
    names = {v: k for k, v in METRICS.items()}
    out = dict.fromkeys(METRICS)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0].removesuffix("_total")
        key = names.get(name)
        if key is None:
            continue
        try:  # name{labels} value, or name value
            value = float(line.rsplit("}", 1)[-1].split()[0 if "}" in line else 1])
        except (ValueError, IndexError):
            continue
        if out[key] is None:
            out[key] = value
        else:
            out[key] = max(out[key], value) if key == "kv_usage" else out[key] + value
    return out


def arm_of(raw, run, order):
    """Which arm is running, in its true role, from the logs bench ab has opened so far."""
    for slot, other in (("plan", "baseline"), ("baseline", "plan")):  # the second arm first
        if (Path(raw) / f"{run}.{slot}.0.log").exists():
            return other if order == "R" else slot
    return ""


class Telemetry(threading.Thread):
    """GPU and CPU every 2 s, each replica's ``/metrics`` every 5 s. Reported, never used to
    exclude. A sample that fails is skipped: telemetry never stops a run."""

    def __init__(self):
        super().__init__(daemon=True)
        self.tag = None  # (run, order) while a run is measuring
        self.stop_flag = threading.Event()
        self.errors = set()
        self.prev = None  # the last CPU snapshot
        self.files = {
            "gpu": (OUT / "gpu-log.csv", f"time,{GPU_FIELDS},run,arm"),
            "cpu": (OUT / "cpu-log.csv", "time,run,arm,busy_share," + ",".join(GROUPS)),
            "metrics": (OUT / "metrics-log.csv", "time,run,arm,port," + ",".join(METRICS)),
        }
        for path, header in self.files.values():
            path.write_text(header + "\n")

    def add(self, which, rows):
        with self.files[which][0].open("a") as f:
            f.write("".join(",".join(map(str, r)) + "\n" for r in rows))

    def attempt(self, what, *args):
        try:
            getattr(self, what)(*args)
        except Exception as e:
            if what not in self.errors:  # say it once
                self.errors.add(what)
                print(f"telemetry {what}: {e!r}", flush=True)

    def gpu(self, now, run, arm):
        text = capture(
            "nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits", timeout=10
        )
        cells = ([s.strip() for s in line.split(",")] for line in text.splitlines())
        rows = [[now, *c, run, arm] for c in cells if c[0].isdigit()]
        if not rows:  # say why, once, rather than leave the log silently empty
            raise RuntimeError(f"nvidia-smi gave no rows: {text[:200]!r}")
        self.add("gpu", rows)

    def cpu(self, now, run, arm):
        cur = cpu_snapshot()
        if self.prev:
            share, secs = cpu_delta(self.prev, cur, os.sysconf("SC_CLK_TCK"))
            self.add("cpu", [[now, run, arm, f"{share:.4f}", *(f"{secs[g]:.2f}" for g in GROUPS)]])
        self.prev = cur

    def metrics(self, now, run, arm):
        for port in PORTS:
            try:
                url = f"http://127.0.0.1:{port}/metrics"
                with urllib.request.urlopen(url, timeout=2) as r:
                    values = parse_metrics(r.read().decode(errors="replace"))
            except OSError:  # no server on this port, or not up yet
                continue
            cells = ["" if values[k] is None else values[k] for k in METRICS]
            self.add("metrics", [[now, run, arm, port, *cells]])

    def run(self):
        next_metrics = 0.0
        while not self.stop_flag.is_set():
            start = time.monotonic()
            run, order = self.tag or ("", "F")
            row = (round(time.time(), 2), run, arm_of(RAW, run, order) if run else "")
            self.attempt("gpu", *row)
            self.attempt("cpu", *row)
            if start >= next_metrics:
                next_metrics = start + 5
                self.attempt("metrics", *row)
            self.stop_flag.wait(max(0.1, 2 - (time.monotonic() - start)))

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=30)


# ------------------------------------------------------------------------------ machine state


def gpu_memory():
    """MiB in use per card, or None if nvidia-smi cannot say."""
    text = capture(
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", timeout=30
    )
    try:
        return [int(x) for x in text.split()]
    except ValueError:
        return None


def leftovers(root="/proc", own=None):
    """Engine processes still alive, this process and its ancestors aside."""
    table = processes(root)
    mine, pid = set(), os.getpid() if own is None else own
    while pid in table and pid not in mine:
        mine.add(pid)
        pid = table[pid][2]
    return sorted(
        p
        for p, (cmd, _, _) in table.items()
        if p not in mine and ("VLLM::" in cmd or f"{VENV}/" in cmd)
    )


def dirty(mem, pids):
    """Why the machine is not ready to measure, or ""."""
    why = []
    if mem is None or len(mem) != 2:
        why.append("cannot read both cards' memory")
    elif max(mem) > GPU_FREE_MIB:
        why.append(f"GPU memory in use: {mem} MiB")
    if pids:
        why.append(f"leftover engine processes: {pids}")
    return "; ".join(why)


def machine_state():
    pids = leftovers()
    return dirty(gpu_memory(), pids), pids


def wait_clean(state=machine_state, kill=os.kill, limit=60.0, sleep=time.sleep):
    """ "" once the machine is ready, else after ``limit`` seconds of cleaning up, why not."""
    deadline = time.monotonic() + limit
    while True:
        why, pids = state()
        if not why or time.monotonic() >= deadline:
            return why
        print("not clean:", why, flush=True)
        for p in pids:
            with contextlib.suppress(OSError):
                kill(p, signal.SIGKILL)
        sleep(2)


def run_limited(argv, timeout, cwd=None, grace=30):
    """(status, reason) of ``argv`` in its own process group, which is killed afterwards."""
    proc = subprocess.Popen([str(a) for a in argv], cwd=cwd, start_new_session=True)

    def signal_group(sig):
        with contextlib.suppress(OSError):  # the group is already gone
            os.killpg(proc.pid, sig)

    try:
        rc = proc.wait(timeout)
    except subprocess.TimeoutExpired:
        signal_group(signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(grace)
        return "timeout", f"killed after {timeout:.0f} s"
    finally:
        signal_group(signal.SIGKILL)
        proc.wait()
    return ("ok", "") if rc == 0 else ("failed", f"exit status {rc}")


# ------------------------------------------------------------------------------------ sessions


def launch_order(entry):
    """The (first, second) launch files of a schedule entry: R launches the plan first."""
    pair = (entry["baseline"], entry["plan"])
    first, second = pair[::-1] if entry["order"] == "R" else pair
    return f"{first}.vllm.json", f"{second}.vllm.json"


def bench_argv(entry, point):
    first, second = launch_order(entry)
    return [
        VENV / "bin/lamport",
        "bench",
        "ab",
        OUT / second,
        "--baseline",
        OUT / first,
        "--model",
        point["model"],
        "--prompt-tokens",
        point["prompt_tokens"],
        "--output-tokens",
        point["output_tokens"],
        "--concurrency",
        entry["concurrency"],
        "--requests",
        entry["requests"],
        "--seed",
        entry["seed"],
        "--engine-bin",
        VENV / "bin/vllm",
        "-o",
        RAW / f"{entry['run']}.json",
    ]


def enough_time(left, longest):
    return left >= max(1.3 * longest, SHORTEST_RUN)


def compiled():
    """The Triton kernels compiled so far (its on-disk cache)."""
    return {str(p.relative_to(TRITON_CACHE)) for p in TRITON_CACHE.rglob("*.cubin")}


def show(prefix):
    """The engine log lines that say what ran, and the tail."""
    for log in sorted(RAW.glob(f"{prefix}.*.log")):
        lines = log.read_text(errors="replace").splitlines()
        print(f"--- {log.name} ({len(lines)} lines)")
        for line in [s for s in lines if any(m in s for m in MARKERS)][:25]:
            print(line[:300])
        print(f"--- {log.name} tail")
        for line in lines[-15:]:
            print(line[:300])


def record(name, doc):
    (OUT / name).write_text(json.dumps(doc, indent=1) + "\n")


def one_run(entry, point, telemetry, left):
    """Guard, measure, publish. Returns the run's record."""
    name = entry["run"]
    rec = {
        "run": name,
        "order": entry["order"],
        "status": "running",
        "reason": "",
        "started": time.time(),
    }
    record(f"{name}.run.json", rec)
    why = wait_clean()
    if why:  # never measure on a machine that is not clean
        rec.update(status="guard", reason=why)
    else:
        before = compiled()
        telemetry.tag = (name, entry["order"])
        try:
            limit = min(RUN_TIMEOUT, left)
            status, reason = run_limited(bench_argv(entry, point), limit, cwd=MODELS)
        finally:
            telemetry.tag = None
        if status == "timeout":
            reason += ", the per-run limit" if limit == RUN_TIMEOUT else ", the kernel time left"
        new = sorted(compiled() - before)
        (OUT / f"{name}.triton-new.txt").write_text("".join(f"{k}\n" for k in new))
        if status == "ok":
            try:
                sh(
                    VENV / "bin/python",
                    OUT / "publish.py",
                    RAW / f"{name}.json",
                    OUT / f"{name}.json",
                    entry["order"],
                )
            except subprocess.CalledProcessError as e:
                status, reason = "failed", f"publish.py exit status {e.returncode}"
        rec.update(status=status, reason=reason)
    rec["ended"] = time.time()
    record(f"{name}.run.json", rec)
    return rec


def session(config):
    cfg = json.loads(FILES[config])  # noqa: F821
    schedule = cfg["schedules"][MODE]  # noqa: F821
    setup(sorted({cfg["points"][e["point"]]["model"] for e in schedule}))
    record("config.json", {**cfg, "session": MODE})  # noqa: F821
    record("orders.json", {e["run"]: e["order"] for e in schedule})
    telemetry = Telemetry()
    telemetry.start()
    longest, not_started = 0.0, []
    for i, entry in enumerate(schedule):
        left = TIMEOUT - (time.monotonic() - T0) - MARGIN  # noqa: F821
        if not enough_time(left, longest):
            not_started = [e["run"] for e in schedule[i:]]
            print(f"{left:.0f} s left: not starting {not_started}", flush=True)
            break
        t = time.monotonic()
        try:
            rec = one_run(entry, cfg["points"][entry["point"]], telemetry, left)
        except Exception as e:  # one broken run must not lose the session
            traceback.print_exc()
            rec = {
                "run": entry["run"],
                "order": entry["order"],
                "status": "failed",
                "reason": f"runner error: {e!r}",
            }
            record(f"{entry['run']}.run.json", rec)
        longest = max(longest, time.monotonic() - t)
        print(entry["run"], rec["status"], rec["reason"], flush=True)
        if rec["status"] not in ("ok", "guard"):  # keep going: a failed run is reported
            show(entry["run"])
    record("not-started.json", not_started)
    telemetry.stop()


if __name__ == "__main__":
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["TRITON_CACHE_DIR"] = str(TRITON_CACHE)
    if MODE == "link":  # noqa: F821
        setup([])
    else:
        session("config.pilot.json" if MODE == "pilot" else "config.json")  # noqa: F821
