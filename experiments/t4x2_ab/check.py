"""Apply PROTOCOL.md to a finished session: the void rules, whether it is usable, the analysis.

Usage:

    python check.py SESSION_OUT_DIR [--plan-from SESSION_A_OUT_DIR]
    python check.py --selftest

One session's ``out/`` directory at a time; sessions are never merged. Session D's controls are
printed beside the plan arm of its own ``d1`` and ``d2``. ``--plan-from`` names another session
to take the plan arm from if neither is valid.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lamport import bench
from lamport.tdist import t975

METRICS = ("output_tok_s", "tpot_mean_s", "ttft_p50_s", "ttft_p99_s")
SIMULATED = METRICS[:3]  # the metrics the simulator forecasts
MIN_PAIRS = {"primary": (6, 3), "secondary": (3, 1), "boundary": (3, 1)}  # total, per order
MIN_AA = {"A": 2, "B": 2, "C": 2, "D": 1}  # valid A/A controls a usable session needs
NO_VERDICT = ("pilot", "D")  # descriptive sessions
PLANNERS = ("uncalibrated", "calibrated")
JIT = "Triton kernel JIT compilation during inference"
BACKENDS = re.compile(r"Using \[([^\]]*)\] all-reduce backends .* for group 'tp:")
PILOT_HOST = Path(__file__).resolve().parent / "sessions/pilot-1/host.json"
SCORER = Path(__file__).resolve().parents[1] / "hackathon" / "score.py"


def geomean_ci(xs: list[float]) -> tuple[float, float, float]:
    """Geometric mean and its 95% t interval on the logs (infinite with one value)."""
    logs = [math.log(x) for x in xs]
    n, m = len(logs), sum(logs) / len(logs)
    half = math.inf
    if n > 1:
        half = t975(n - 1) * math.sqrt(sum((v - m) ** 2 for v in logs) / (n - 1) / n)
    return math.exp(m), math.exp(m - half), math.exp(m + half)


def load(path: Path):
    """A JSON file, or None if there is none or it was cut off."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def ratios_of(doc: dict) -> dict[str, tuple[float, float, float]]:
    """Plan/default (ratio, low, high) per metric of a published file; a void run may lack some."""
    row = {}
    for k in METRICS:
        m = doc["comparison"]["metrics"].get(k, {})
        if m.get("ratio") and m.get("ci95") and all(m["ci95"]):
            row[k] = (m["ratio"], *m["ci95"])
    return row


def slot_of(role: str, order: str) -> str:
    """The name ``bench ab`` gave a true role's logs: order R launched the plan as "baseline"."""
    if order != "R":
        return role
    return "plan" if role == "baseline" else "baseline"


def jit_line(out: Path, name: str) -> str:
    logs = list((out / "raw").glob(f"{name}.*.log"))
    hits = sum(JIT in f.read_text(errors="replace") for f in logs)
    return f"JIT line in {hits} of {len(logs)} engine logs"


def vllm_p2p(out: Path, schedule: list) -> bool | None:
    """Peer to peer as vLLM acted on it: whether a default (tp=2) engine chose its own
    all-reduce, "CUSTOM". None if no such engine log says."""
    for e in schedule:
        slot = slot_of("baseline", e["order"])
        for log in sorted((out / "raw").glob(f"{e['run']}.{slot}.*.log")):
            if found := BACKENDS.search(log.read_text(errors="replace")):
                return "'CUSTOM'" in found[1]
    return None


def packages(out: Path) -> str:
    """The session's installed packages against the pilot's."""
    here, pilot = load(out / "host.json"), load(PILOT_HOST)
    if not here or not pilot:
        return "packages: no host.json to compare with the pilot's"
    a, b = (set(d["freeze"].split("\n")) - {""} for d in (here, pilot))
    if a == b:
        return f"packages: the same {len(a)} as the pilot's"
    return "\n".join(
        [
            "packages: differ from the pilot's",
            *(f"  only here: {x}" for x in sorted(a - b)),
            *(f"  only in the pilot: {x}" for x in sorted(b - a)),
        ]
    )


# ----------------------------------------------------------------------------------- telemetry


def num(s) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def csv_rows(path: Path) -> list[dict[str, str]]:
    """A log's complete rows; a line cut off when the session died is skipped."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return []
    lines = text.split("\n")[:-1]  # what follows the last newline is not a whole line
    if not lines:
        return []
    head = lines[0].split(",")
    cells = (line.split(",") for line in lines[1:])
    return [dict(zip(head, c, strict=True)) for c in cells if len(c) == len(head)]


def peak_sum(rows: list[dict], col: str) -> float | None:
    """The highest value of ``col`` summed over replicas sampled at the same time."""
    at: dict[str, float] = {}
    for r in rows:
        if (v := num(r.get(col))) is not None:
            at[r["time"]] = at.get(r["time"], 0.0) + v
    return max(at.values(), default=None)


def final_sum(rows: list[dict], col: str) -> float | None:
    """A counter's last value (its highest), summed over replicas."""
    last: dict[str, float] = {}
    for r in rows:
        if (v := num(r.get(col))) is not None:
            last[r["port"]] = max(v, last.get(r["port"], 0.0))
    return sum(last.values()) if last else None


def share(a: float | None, b: float | None) -> float | None:
    return None if a is None or not b else a / b


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def telemetry(out: Path) -> dict[tuple[str, str], dict]:
    """Per (run, arm), over the samples taken while requests were in the engine (the whole arm,
    and it says so, if ``/metrics`` never showed any)."""
    logs: dict[tuple[str, str], dict[str, list]] = {}
    for kind in ("gpu", "cpu", "metrics"):
        for r in csv_rows(out / f"{kind}-log.csv"):
            key = r.get("run", ""), r.get("arm", "")
            logs.setdefault(key, {"gpu": [], "cpu": [], "metrics": []})[kind].append(r)
    result = {}
    for key, k in logs.items():
        m = k["metrics"]
        busy = [
            t
            for r in m
            if (num(r.get("running")) or 0) + (num(r.get("waiting")) or 0) > 0
            and (t := num(r.get("time"))) is not None
        ]
        gpu, cpu = k["gpu"], k["cpu"]
        if busy:
            lo, hi = min(busy), max(busy)
            gpu, cpu = (
                [r for r in rows if lo <= (num(r.get("time")) or 0) <= hi] for rows in (gpu, cpu)
            )
        cards = sorted({r["index"] for r in gpu})
        groups = [
            c for c in (cpu[0] if cpu else {}) if c not in ("time", "run", "arm", "busy_share")
        ]
        result[key] = {
            "window": "under load" if busy else "whole arm",
            "preemptions": final_sum(m, "preemptions"),
            "peak_running": peak_sum(m, "running"),
            "peak_waiting": peak_sum(m, "waiting"),
            "peak_kv": max(
                (v for r in m if (v := num(r.get("kv_usage"))) is not None), default=None
            ),
            "prefix_hit_share": share(final_sum(m, "prefix_hits"), final_sum(m, "prefix_queries")),
            "queue_mean_s": share(final_sum(m, "queue_sum_s"), final_sum(m, "queue_count")),
            "gpu_util": {
                c: mean([num(r["utilization.gpu"]) for r in gpu if r["index"] == c]) for c in cards
            },
            "cpu_busy": mean([num(r.get("busy_share")) for r in cpu]),
            "cpu_s": {g: sum(num(r[g]) or 0 for r in cpu) for g in groups},
        }
    return result


def fmt(v: float | None, spec: str = ".0f") -> str:
    return "n/a" if v is None else format(v, spec)


def arm_line(role: str, doc: dict, t: dict | None) -> str:
    text = f"    {role:8} {fmt(doc[role]['summary'].get('output_tok_s'))} tok/s"
    if t is None:
        return text + "; no telemetry"
    util = "/".join(fmt(v) for v in t["gpu_util"].values()) or "n/a"
    cpu = ", ".join(f"{g} {v:.0f}" for g, v in t["cpu_s"].items()) or "n/a"
    return (
        f"{text}; peak running {fmt(t['peak_running'])}, waiting {fmt(t['peak_waiting'])}, "
        f"preemptions {fmt(t['preemptions'])}, peak KV {fmt(t['peak_kv'], '.0%')}, "
        f"prefix hits {fmt(t['prefix_hit_share'], '.1%')}, "
        f"queue {fmt(t['queue_mean_s'], '.2f')} s, GPU util {util} %, "
        f"CPU busy {fmt(t['cpu_busy'], '.0%')}, CPU s: {cpu} ({t['window']})"
    )


def gpu_summary(path: Path) -> str:
    """``gpu-log.csv`` per card over the whole session."""
    if not path.is_file():
        return "gpu-log.csv: missing"
    cards: dict[str, list[tuple]] = {}
    for r in csv_rows(path):
        values = [num(r.get(k)) for k in ("temperature.gpu", "clocks.gr", "power.draw")]
        if None not in values:
            reason = r.get("clocks_throttle_reasons.active")
            cards.setdefault(r["index"], []).append((*values, reason))
    text = [f"gpu-log.csv, {len(cards)} cards"]
    for gpu, samples in sorted(cards.items()):
        temps, clocks, power, reasons = zip(*samples, strict=True)
        text.append(
            f"  GPU {gpu}: {len(samples)} samples, {min(temps):.0f}-{max(temps):.0f} C, "
            f"graphics clock min/median/max {min(clocks):.0f}/{statistics.median(clocks):.0f}/"
            f"{max(clocks):.0f} MHz, power max {max(power):.0f} W, throttle reasons (samples) "
            + ", ".join(f"{k} ({v})" for k, v in Counter(reasons).most_common())
        )
    return "\n".join(text)


# ---------------------------------------------------------------------------------- void rules


def problems(out: Path, entry: dict, cfg: dict, rec: dict) -> list[str]:
    """Why a run is void, by the protocol's rules; empty if it is valid."""
    name, order = entry["run"], entry["order"]
    if rec["status"] != "ok":  # failed, timeout or the machine-state guard
        return [f"{rec['status']}: {rec['reason']}"]
    doc = load(out / f"{name}.json")
    if doc is None:
        return ["no readable result file"]
    model = cfg["points"][entry["point"]]["model"]
    found = list(doc["comparison"]["warnings"])
    if "output_tok_s" not in ratios_of(doc):
        found.append("no throughput ratio in the result file")
    for role in ("baseline", "plan"):
        res = doc[role]
        want = json.loads((out / f"{entry[role]}.vllm.json").read_text())
        got = res["launch"]
        if (got["args"], got["replicas"]) != (want["args"], want["replicas"]):
            found.append(f"{role} arm did not run the {entry[role]} launch")
        if res["summary"]["requests"] != entry["requests"]:
            found.append(f"{role} arm counted {res['summary']['requests']} requests")
        if (res["concurrency"], res["seed"], res["model"]) != (
            entry["concurrency"],
            entry["seed"],
            model,
        ):
            found.append(f"{role} arm ran a different workload")
        logs = list((out / "raw").glob(f"{name}.{slot_of(role, order)}.*.log"))
        if len(logs) != want["replicas"]:
            found.append(f"{role} arm has {len(logs)} engine logs")
    new = out / f"{name}.triton-new.txt"
    if not new.is_file():
        found.append("no record of the Triton cache")
    elif new.read_text().strip():
        found.append("a Triton kernel was compiled cold, not loaded from the primed cache")
    return found


def finished(out: Path, name: str) -> dict | None:
    """The runner's record of a run it finished, one way or another."""
    rec = load(out / f"{name}.run.json")
    return rec if rec and rec.get("status") != "running" else None


def plan_arm_tok_s(out: Path) -> float | None:
    """Median output tokens/s of the plan arm over a session's valid primary pairs."""
    cfg = load(out / "config.json")
    if cfg is None:
        return None
    values = []
    for e in cfg["schedules"][cfg["session"]]:
        rec = finished(out, e["run"])
        is_pair = e["kind"] == "pair" and e["point"] == "primary"
        if is_pair and rec and not problems(out, e, cfg, rec):
            values.append(load(out / f"{e['run']}.json")["plan"]["summary"]["output_tok_s"])
    return statistics.median(values) if values else None


# ------------------------------------------------------------------------------------ analysis


def inside(x: float, lo: float, hi: float) -> str:
    if math.isinf(hi):
        return "no interval"
    return "inside" if lo <= x <= hi else "outside"


def print_forecasts(point: dict, host: str, pooled: dict, measured: dict) -> None:
    """The frozen forecasts for this kind of host beside what was measured."""
    for planner in PLANNERS:
        f = point["forecasts"][host][planner]
        dec, sim = f["decode_only"], f["simulated"]
        _, lo, hi = pooled["output_tok_s"]
        print(f"  forecast, {planner} (this planner picks {f['planner_split']} here):")
        print(
            f"    decode-only output_tok_s ratio {dec['ratio']:.3f} "
            f"({inside(dec['ratio'], lo, hi)})"
        )
        print(
            "    simulated  "
            + "  ".join(
                f"{k} {sim['ratio'][k]:.3f} ({inside(sim['ratio'][k], *pooled[k][1:])})"
                for k in SIMULATED
                if k in pooled
            )
        )
        bound = f["bound"]["tok_s"]
        for role, key in (("baseline", "baseline_tok_s"), ("plan", "plan_tok_s")):
            got = measured[role]
            print(
                f"    {role:8} tok/s: decode-only {dec[key]:.0f}, simulated "
                f"{sim[role]['output_tok_s']:.0f}, measured {got:.0f} "
                f"({got / bound:.0%} of the planner's decode-only ceiling {bound:.0f})"
            )


def control_of(entry: dict) -> str:
    return entry["run"].rsplit("_", 1)[0]


def unusable(
    session: str, schedule: list, aa: dict, pairs: dict, controls: list, missing: list
) -> list[str]:
    """Why a session is not usable (PROTOCOL.md, "Rules for sessions"); empty if it is."""
    why = [f"incomplete session, missing {', '.join(missing)}"] if missing else []
    if len(aa) < MIN_AA[session]:
        n_aa = sum(e["kind"] == "aa" for e in schedule)
        why.append(f"{len(aa)} of {n_aa} A/A controls valid, needs {MIN_AA[session]}")
    for point in dict.fromkeys(e["point"] for e in schedule if e["kind"] == "pair"):
        total, each = (1, 0) if session == "D" else MIN_PAIRS[point]  # D: d1 or d2
        n = Counter(e["order"] for e, _, _ in pairs.get(point, []))
        if n.total() < total or min(n["F"], n["R"]) < each:
            why.append(
                f"{point}: {n.total()} valid pairs (F {n['F']}, R {n['R']}), needs {total}"
                + (f" with at least {each} in each order" if each else "")
            )
    wanted = dict.fromkeys(control_of(e) for e in schedule if e["kind"] == "control")
    got = {control_of(e) for e, _, _ in controls}
    if lost := [c for c in wanted if c not in got]:
        why.append(f"no valid run of {', '.join(lost)}")
    return why


def verdict_of(why: list, aa: dict, tput: tuple | None) -> str:
    """A point's verdict; ``why`` is ``unusable``'s answer for its session."""
    if why:
        return "no verdict: " + "; ".join(why)
    g, lo, hi = tput
    noise = max(abs(math.log(a)) for a in aa.values())
    if (lo > 1 or hi < 1) and abs(math.log(g)) > noise:
        return "plan faster" if g > 1 else "plan slower"
    return "no difference shown"


def analyse(out: Path, plan_from: Path | None = None) -> dict:
    cfg = json.loads((out / "config.json").read_text())
    session = cfg["session"]
    schedule = cfg["schedules"][session]
    link = load(out / "link.json") or {}
    seen = vllm_p2p(out, schedule)
    p2p = link.get("p2p_0_to_1") if seen is None else seen
    source = "link.json" if seen is None else "vLLM's engine log"
    used = link.get("vllm_custom" if p2p else "nccl")
    host = "no_p2p" if p2p is False else "p2p"
    print(f"session {session}")
    print(
        "link: "
        + (
            f"{used['beta_bytes_per_s'] / 1e9:.2f} GB/s, {used['alpha_s'] * 1e6:.0f} us, "
            if used
            else "not measured, "
        )
        + f"peer to peer {p2p} (from {source})"
    )
    if seen is not None and link.get("p2p_0_to_1") not in (None, seen):
        print(f"! link.json says peer to peer {link['p2p_0_to_1']}; vLLM's own choice is used")
    print(packages(out))
    tele = telemetry(out)
    pairs: dict[str, list] = {}  # point -> (entry, ratios, result)
    controls, aa, void, missing, scored = [], {}, {}, [], None
    primed = list(out.glob("prime_*.triton-new.txt"))
    if not any(f.read_text().strip() for f in primed):
        print("! priming recorded no kernel: the cold-compile rule saw nothing and proves nothing")
    for entry in schedule:
        name, kind, order = entry["run"], entry["kind"], entry["order"]
        rec = finished(out, name)
        if rec is None:
            missing.append(name)
            print(f"{name}: MISSING, the session did not finish this run")
            continue
        if kind == "prime":
            print(f"{name}: priming, discarded ({rec['status']}); {jit_line(out, name)}")
            continue
        bad = problems(out, entry, cfg, rec)
        doc = load(out / f"{name}.json") if rec["status"] == "ok" else None
        row = ratios_of(doc) if doc else {}
        print(
            f"{name} {'AA' if kind == 'aa' else order:2} "
            + (f"VOID ({'; '.join(bad)}) " if bad else "")
            + "  ".join(f"{k} {r:.3f} [{lo:.3f}, {hi:.3f}]" for k, (r, lo, hi) in row.items())
            + ("" if row else "no ratios")
            + f"; {jit_line(out, name)}"
        )
        for role in ("baseline", "plan") if doc else ():
            print(arm_line(role, doc, tele.get((name, role))))
        if bad:
            void[name] = bad
        elif kind == "aa":
            aa[name] = row["output_tok_s"][0]
        elif kind == "control":
            controls.append((entry, row, doc))
        else:
            pairs.setdefault(entry["point"], []).append((entry, row, doc))
            first = entry["point"] == "primary" and order == "F" and scored is None
            if first and session == "A":  # the scored file is session A's
                scored = name
    n_aa = sum(e["kind"] == "aa" for e in schedule)
    print(
        f"\nA/A output_tok_s, valid: {', '.join(f'{k} {v:.3f}' for k, v in aa.items()) or 'none'}"
        f" ({len(aa)} of {n_aa})"
    )
    why = []
    if session != "pilot":
        why = unusable(session, schedule, aa, pairs, controls, missing)
        print("usable: " + (f"no ({'; '.join(why)})" if why else "yes"))

    verdicts = {}
    points = dict.fromkeys(e["point"] for e in schedule if e["kind"] == "pair")
    for name in points if session not in NO_VERDICT else ():
        point, runs = cfg["points"][name], pairs.get(name, [])
        print(
            f"\n{name}: {point['model']} C={point['concurrency']}, {len(runs)} valid pairs, "
            "plan / default"
        )
        if name == "boundary":
            print("  'plan' is two replicas forced; Lamport's choice here is the default (tp=2)")
        pooled = {}
        for k in METRICS if runs else ():
            if any(k not in row for _, row, _ in runs):
                continue
            pooled[k] = g, lo, hi = geomean_ci([row[k][0] for _, row, _ in runs])
            by = {
                o: geomean_ci([row[k][0] for e, row, _ in runs if e["order"] == o])[0]
                for o in ("F", "R")
                if any(e["order"] == o for e, _, _ in runs)
            }
            print(
                f"  {k}: {g:.3f} [{lo:.3f}, {hi:.3f}]  "
                + "  ".join(f"{o} {v:.3f}" for o, v in by.items())
            )
        if "output_tok_s" in pooled:
            measured = {
                role: statistics.median(d[role]["summary"]["output_tok_s"] for _, _, d in runs)
                for role in ("baseline", "plan")
            }
            print_forecasts(point, host, pooled, measured)
        verdicts[name] = verdict_of(why, aa, pooled.get("output_tok_s"))
        print(f"  verdict: {verdicts[name]}")
    if session == "pilot":
        print("\npilot: the pipeline only; no verdict, and no timing here is a result")
    elif session in NO_VERDICT:
        print(f"\nsession {session}: controls; descriptive, no verdict")

    if controls:
        print(
            "\ncontrols, each against the default (descriptive; a cause read into them is a "
            "hypothesis unless the control isolates it)"
        )
        here = plan_arm_tok_s(out)
        there = plan_arm_tok_s(plan_from) if plan_from else None
        plan = (
            f"{here:.0f} tok/s (median over this session's valid pairs)"
            if here
            else f"{there:.0f} tok/s (another session, maybe another host)"
            if there
            else "not run in this session; see --plan-from"
        )
        print(f"  primary plan arm: {plan}")
    for entry, row, doc in controls:
        control = control_of(entry)
        tok = doc["plan"]["summary"]["output_tok_s"]
        print(
            f"  {entry['run']}: "
            + "  ".join(f"{k} {r:.3f} [{lo:.3f}, {hi:.3f}]" for k, (r, lo, hi) in row.items())
            + f"; control arm {tok:.0f} tok/s at C={entry['concurrency']}"
        )
        for planner in PLANNERS:
            f = cfg["points"][entry["point"]].get("forecasts", {}).get(host, {}).get(planner, {})
            if control in f.get("controls", {}):
                print(f"    simulated, {planner}: {f['controls'][control]['output_tok_s']:.0f}")
        if control == "k_solo":
            print(f"    2 x k_solo {2 * tok:.0f} tok/s")

    print(f"\n{gpu_summary(out / 'gpu-log.csv')}")
    if scored:
        r = subprocess.run(
            [sys.executable, str(SCORER), "bench", str(out / f"{scored}.json")],
            capture_output=True,
            text=True,
            check=False,
        )
        note = (
            " This session is not usable: the file counts only if no A attempt is." if why else ""
        )
        print(
            f"\nscorer on {scored}.json, the first valid F pair of the primary point (one pair "
            f"carries no between-launch error).{note}\n{r.stdout}{r.stderr}"
        )
    elif session == "A":
        print("\nscorer: no valid F pair of the primary point in this session")
    return {
        "verdicts": verdicts,
        "usable": None if session == "pilot" else not why,
        "void": void,
        "aa": aa,
        "missing": missing,
        "scored": scored,
    }


# ------------------------------------------------------------------------------------ selftest

FAKE_C = {"primary": 4, "secondary": 2, "boundary": 8}


def fake_config(session: str) -> dict:
    """A small config with the real schedules, so the thresholds meet them."""
    from gate import pilot_schedule, schedules

    def forecast(ratio: float) -> dict:
        arms = {"output_tok_s": 100.0, "tpot_mean_s": 0.01, "ttft_p50_s": 0.1}
        return {
            "planner_split": "tp1 dp2",
            "decode_only": {"baseline_tok_s": 100.0, "plan_tok_s": 100 * ratio, "ratio": ratio},
            "simulated": {"baseline": arms, "plan": arms, "ratio": dict.fromkeys(SIMULATED, ratio)},
            "controls": {"k_solo": {"concurrency": 2, **arms}},
            "bound": {"tpot_s": 0.01, "tok_s": 1000.0},
        }

    hosts = {h: {p: forecast(r) for p in PLANNERS} for h, r in (("p2p", 1.5), ("no_p2p", 1.4))}
    points = {
        k: {
            "model": "m",
            "concurrency": c,
            "prompt_tokens": 384,
            "output_tokens": 128,
            "forecasts": hosts,
        }
        for k, c in FAKE_C.items()
    }
    plans = schedules(FAKE_C)
    if session == "pilot":
        plans = {"pilot": pilot_schedule(4)}
        points = {"pilot": {"model": "m", "concurrency": 4}}
    return {"seed": 1, "points": points, "schedules": plans, "session": session}


def fake_launch(stem: str) -> dict:
    return {"args": [stem], "replicas": 2 if stem.endswith((".plan", ".forced")) else 1}


def fake_result(entry: dict, stem: str, speed: float) -> dict:
    """One arm as ``lamport bench ab`` writes it: waves of C requests at ``speed``."""
    c, wave = entry["concurrency"], 1.0 / speed
    recs = [
        bench.Record(384, 128, i // c * wave, i // c * wave + 0.2 * wave, (i // c + 1) * wave, 128)
        for i in range(entry["requests"])
    ]
    return {
        "model": "m",
        "concurrency": c,
        "seed": entry["seed"],
        "summary": bench.summarise(recs),
        "records": [vars(r) for r in recs],
        "launch": fake_launch(stem),
    }


def fake_run(
    out: Path,
    entry: dict,
    gain: float = 1.2,
    status: str = "ok",
    cold: str = "",
    swapped: bool = False,
) -> None:
    """The files ``run.py`` leaves for one run. ``swapped``: launched in the wrong order."""
    from publish import publish

    name, order = entry["run"], entry["order"]
    (out / "raw").mkdir(exist_ok=True)
    (out / f"{name}.run.json").write_text(json.dumps({"status": status, "reason": "because"}))
    if status != "ok":
        (out / f"{name}.json").unlink(missing_ok=True)
        return
    speeds = {"baseline": 1.0, "plan": 1.01 if entry["kind"] == "aa" else gain}
    first, second = ("plan", "baseline") if (order == "R") != swapped else ("baseline", "plan")
    raw = {
        "baseline": fake_result(entry, entry[first], speeds[first]),
        "plan": fake_result(entry, entry[second], speeds[second]),
    }
    raw["comparison"] = bench.finite(bench.compare(raw["baseline"], raw["plan"]))
    (out / "raw" / f"{name}.json").write_text(json.dumps(raw))
    publish(out / "raw" / f"{name}.json", out / f"{name}.json", order)
    for slot in ("baseline", "plan"):
        for i in range(raw[slot]["launch"]["replicas"]):
            (out / "raw" / f"{name}.{slot}.{i}.log").write_text(JIT)
    (out / f"{name}.triton-new.txt").write_text(cold)


def fake_session(out: Path, session: str, gains: dict | None = None, **changed: dict) -> dict:
    """A finished session in ``out``; ``changed`` overrides a run's ``fake_run`` arguments."""
    cfg = fake_config(session)
    (out / "config.json").write_text(json.dumps(cfg))
    gains = {"primary": 1.2, "secondary": 1.2, "boundary": 0.7, **(gains or {})}
    for i, e in enumerate(cfg["schedules"][session]):
        for role in ("baseline", "plan"):
            (out / f"{e[role]}.vllm.json").write_text(json.dumps(fake_launch(e[role])))
        gain = gains.get(e["point"], 1.2) * (1 + i % 3 / 100)
        fake_run(out, e, **{"gain": gain, **changed.get(e["run"], {})})
    return cfg


def quiet(out: Path, **kw) -> tuple[dict, str]:
    with contextlib.redirect_stdout(io.StringIO()) as text:
        result = analyse(out, **kw)
    return result, text.getvalue()


def fake_telemetry(out: Path) -> None:
    """Logs for run p1, each ending in a line cut off mid-write."""
    (out / "gpu-log.csv").write_text(
        "time,index,temperature.gpu,clocks.gr,power.draw,memory.used,utilization.gpu,"
        "clocks_throttle_reasons.active,run,arm\n"
        "1,0,40,300,30.0,9,0,0x1,p1,plan\n"  # loading: outside the load window
        "10,0,70,1500,70.0,9000,90,0x4,p1,plan\n"
        "10,1,60,1500,60.0,9000,50,0x4,p1,plan\n"
        "12,1,4"
    )
    (out / "cpu-log.csv").write_text(
        "time,run,arm,busy_share,api_server,engine,client,engine_other,rest\n"
        "1,p1,plan,1.0,9,9,9,9,9\n10,p1,plan,0.5,1,2,0.5,0,0.1\n12,p1,pl"
    )
    (out / "metrics-log.csv").write_text(
        "time,run,arm,port,running,waiting,kv_usage,preemptions,prompt_tokens,generation_tokens,"
        "prefix_hits,prefix_queries,queue_sum_s,queue_count\n"
        "9,p1,plan,8000,2,1,0.5,0,10,5,0,100,1,2\n9,p1,plan,8001,2,0,0.9,1,10,5,50,100,1,2\n"
        "11,p1,plan,8000,2,0,0.4,3,20,9,0,200,2,4\n11,p1,plan,8001,1,0,0.2,,20,9,50,200,2,4\n"
        "13,p1,plan,8000,2,0,0.4,3,2"
    )


def selftest() -> None:
    saved, bench.BOOTSTRAP = bench.BOOTSTRAP, 50  # the intervals' precision is not under test
    try:
        with tempfile.TemporaryDirectory() as d:
            _cases(Path(d))
    finally:
        bench.BOOTSTRAP = saved
    print("selftest ok")


def _cases(root: Path) -> None:
    def new(name: str) -> Path:
        (root / name).mkdir()
        return root / name

    # a clean session A; R runs are published with the default as baseline
    out = new("a")
    cfg = fake_session(out, "A")
    r, text = quiet(out)
    assert r["verdicts"] == {"primary": "plan faster"}, r
    assert not r["void"] and not r["missing"] and len(r["aa"]) == 3 and r["scored"] == "p1", r
    for e in cfg["schedules"]["A"]:
        doc = load(out / f"{e['run']}.json")
        assert doc["baseline"]["launch"]["args"] == [e["baseline"]], e
        assert doc["plan"]["launch"]["args"] == [e["plan"]], e
        assert (e["kind"] != "pair") or doc["comparison"]["metrics"]["output_tok_s"]["ratio"] > 1
    assert "decode-only output_tok_s ratio 1.500 (outside)" in text, text
    assert "scorer on p1.json" in text and "no telemetry" in text, text
    assert "gpu-log.csv: missing" in text and "usable: yes" in text and r["usable"], text
    assert "packages: no host.json" in text, text
    (out / "host.json").write_text(PILOT_HOST.read_text())
    assert "as the pilot's" in packages(out), packages(out)
    (out / "host.json").write_text(json.dumps({"freeze": "x==1\n"}))
    assert "only here: x==1" in packages(out) and "only in the pilot: " in packages(out)

    link = {"p2p_0_to_1": False, "nccl": {"beta_bytes_per_s": 6.5e9, "alpha_s": 1e-4}}
    (out / "link.json").write_text(json.dumps(link))
    fake_telemetry(out)
    t = telemetry(out)[("p1", "plan")]
    assert (t["preemptions"], t["peak_waiting"], t["peak_running"], t["peak_kv"]) == (4, 1, 4, 0.9)
    assert t["prefix_hit_share"] == 0.125 and t["queue_mean_s"] == 0.5, t
    assert t["gpu_util"] == {"0": 90, "1": 50} and t["cpu_busy"] == 0.5, t
    assert t["cpu_s"]["engine"] == 2 and t["window"] == "under load", t
    r, text = quiet(out)
    assert "link: 6.50 GB/s, 100 us, peer to peer False (from link.json)" in text, text
    assert "decode-only output_tok_s ratio 1.400" in text, text
    assert "GPU 0: 2 samples, 40-70 C" in text and "0x4 (1)" in text, text
    # what vLLM did wins over link.json; p2 is order R, so its default arm logged as "plan"
    line = "Using [{}] all-reduce backends (in order) for group 'tp:0' of ['AITER_CUSTOM']"
    log = out / "raw" / "p2.plan.0.log"
    log.write_text(line.format("'CUSTOM', 'PYNCCL'"))
    text = quiet(out)[1]
    assert "peer to peer True (from vLLM's engine log)" in text and "link.json says" in text, text
    assert "decode-only output_tok_s ratio 1.500" in text, text
    log.write_text(line.format("'PYNCCL'"))
    assert "peer to peer False (from vLLM's engine log)" in quiet(out)[1]

    # noise larger than the gain
    out = new("noise")
    fake_session(out, "A", gains={"primary": 1.05, "secondary": 1.05})
    doc = load(out / "aa1.json")
    doc["comparison"]["metrics"]["output_tok_s"] = {"ratio": 1.4, "ci95": [1.3, 1.5]}
    (out / "aa1.json").write_text(json.dumps(doc))
    r, _ = quiet(out)
    assert set(r["verdicts"].values()) == {"no difference shown"}, r

    # two of three A/A controls are enough, one is not
    out = new("aa1")
    fake_session(out, "A", aa2={"status": "failed"})
    r, _ = quiet(out)
    assert set(r["void"]) == {"aa2"} and r["verdicts"]["primary"] == "plan faster", r
    out = new("aa2")
    fake_session(out, "A", aa2={"status": "failed"}, aa3={"status": "guard"})
    r, _ = quiet(out)
    assert "1 of 3 A/A controls valid, needs 2" in r["verdicts"]["primary"], r

    # a timed-out p1 is void, so the first valid F pair, and the scored file, is p4
    out = new("timeout")
    fake_session(out, "A", p1={"status": "timeout"})
    r, text = quiet(out)
    assert r["scored"] == "p4" and r["void"]["p1"] == ["timeout: because"], r
    assert "scorer on p4.json" in text and r["verdicts"]["primary"] == "plan faster", text

    # every run stopped by the guard: complete, but not usable
    out = new("guard")
    runs = fake_config("A")["schedules"]["A"]
    fake_session(out, "A", **{e["run"]: {"status": "guard"} for e in runs})
    r, text = quiet(out)
    assert not r["missing"] and r["usable"] is False and "usable: no (0 of 3 A/A" in text, text
    assert r["verdicts"]["primary"].startswith("no verdict: 0 of 3"), r

    # wrong arms, a cold compile, and a run the session never finished
    out = new("void")
    fake_session(out, "A", p1={"swapped": True}, p4={"cold": "ab/kernel.cubin\n"})
    r, _ = quiet(out)
    assert set(r["void"]) == {"p1", "p4"} and "did not run" in r["void"]["p1"][0], r
    assert "6 valid pairs (F 2, R 4)" in r["verdicts"]["primary"], r
    (out / "p8.run.json").write_text(json.dumps({"status": "running", "reason": ""}))
    r, _ = quiet(out)
    assert r["missing"] == ["p8"], r
    assert all(v.startswith("no verdict: incomplete") for v in r["verdicts"].values()), r

    # session B: secondary and boundary, both A/A at the secondary point needed
    out = new("b")
    fake_session(out, "B")
    r, _ = quiet(out)
    assert r["verdicts"] == {"secondary": "plan faster", "boundary": "plan slower"}, r
    assert r["scored"] is None and not r["void"], r
    (out / "aa2.run.json").write_text(json.dumps({"status": "timeout", "reason": "x"}))
    r, _ = quiet(out)
    assert all("1 of 2 A/A controls" in v for v in r["verdicts"].values()), r

    # enough secondary pairs but too few boundary pairs: neither point gets a verdict
    out = new("b-boundary")
    fake_session(out, "B", b1={"status": "failed"}, b2={"status": "failed"})
    r, _ = quiet(out)
    assert not r["usable"] and set(r["verdicts"]) == {"secondary", "boundary"}, r
    assert all(v.startswith("no verdict: boundary: 2 valid") for v in r["verdicts"].values()), r

    # session D: no verdict, and k_solo beside the plan arm of d1 and d2 in the same session
    out = new("d")
    fake_session(out, "D")
    r, text = quiet(out, plan_from=root / "a")
    assert not r["verdicts"] and not r["void"] and r["scored"] is None, r
    assert "2 x k_solo" in text and "median over this session" in text, text
    assert "session D: controls; descriptive, no verdict" in text and r["usable"], text
    for name in ("d1", "d2"):
        (out / f"{name}.run.json").write_text(json.dumps({"status": "failed", "reason": "x"}))
    assert "another session" in quiet(out, plan_from=root / "a")[1]
    assert "see --plan-from" in quiet(out)[1]
    assert "primary: 0 valid pairs (F 0, R 0), needs 1" in quiet(out)[1]
    out = new("d-control")
    fake_session(out, "D", k_solo_f={"status": "failed"}, k_solo_r={"status": "failed"})
    r, text = quiet(out)
    assert not r["usable"] and "no valid run of k_solo" in text, text

    out = new("pilot")
    fake_session(out, "pilot")
    r, text = quiet(out)
    assert not r["verdicts"] and not r["void"] and "no timing here is a result" in text, (r, text)
    assert r["usable"] is None and "usable:" not in text, text


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--plan-from", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.out:
        analyse(a.out, a.plan_from)
    else:
        ap.error("give a session's out/ directory, or --selftest")


if __name__ == "__main__":
    main()
