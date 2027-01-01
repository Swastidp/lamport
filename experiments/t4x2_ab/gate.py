"""The gate: where does Lamport's plan on two T4 differ from the default (tp=2, one replica), and
by how much does Lamport's own model say it wins? Run from the repository root.

    python experiments/t4x2_ab/gate.py [--machine FILE] [--calibration FILE] [MODEL ...]
    python experiments/t4x2_ab/gate.py --write    # freeze points, forecasts, launch files
    python experiments/t4x2_ab/gate.py --pilot    # the pilot's launch files and schedule
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import yaml
from lamport import _core, bench, planner, serve, simulate

HERE = Path(__file__).parent
SEED = 20270101  # run i of a schedule (from 0) uses SEED + i, in both arms
REPOS = {
    "qwen3-4b": "Qwen/Qwen3-4B",
    "smollm3-3b": "HuggingFaceTB/SmolLM3-3B",
    "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
}
CALIB = "t4x2-pcie-fp16.vllm.calib.yaml"

CONCURRENCY = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CONTEXT = (512, 1024, 2048, 4096, 8192, 16384, 32768)
MODELS = ("qwen3-4b", "smollm3-3b")  # PROTOCOL.md, "Choosing the points"
PILOT = "qwen3-0.6b-base"  # in no scored point
VLLM_MAX_SEQS, VLLM_BATCHED_TOKENS = 256, 2048  # vLLM 0.34.0's defaults per server on a T4


def planned(model: str, machine: str, c: int, ctx: int, calib: str | None = None) -> dict | None:
    return planner.plan(
        f"models/{model}",
        machine,
        concurrency=c,
        context=ctx,
        max_model_len=ctx,
        weight_format="fp16",
        kv_format="fp16",
        engines=["vllm"],
        mode="engine",
        calibration=calib,
    )


def split_of(r: dict) -> str:
    s = r["ir"]["split"]
    return f"tp{s['tp']} dp{s['dp']}"


def row(model: str, machine: str, c: int, ctx: int, calib: str | None) -> dict | None:
    """The plan at one point, or None if nothing fits."""
    r = planned(model, machine, c, ctx, calib)
    if r is None:
        return None
    split = r["ir"]["split"]
    out = {"model": model, "c": c, "ctx": ctx, "tp": split["tp"], "dp": split["dp"], "gain": 1.0}
    if (split["tp"], split["dp"], split["pp"]) != (2, 1, 1):
        cm = _core.CostModel(f"models/{model}/config.json", machine, "{}", calib)
        default = json.dumps(dict(r["plan"], tp=2, dp=1, pp=1))
        t = cm.cycle(default, json.dumps({"contexts": [float(ctx)] * c}))
        out["gain"] = t / r["ir"]["prediction"]["tpot_s"]  # tokens/s, plan / default
    return out


# ------------------------------------------------------------------------------------- points


def largest_gain(model: str, machine: str) -> dict:
    """The cell where the plan is not tp=2 with the largest predicted gain."""
    cells = [row(model, machine, c, ctx, None) for c in CONCURRENCY for ctx in CONTEXT]
    differ = [r for r in cells if r and (r["tp"], r["dp"]) != (2, 1)]
    if differ:
        return max(differ, key=lambda r: r["gain"])
    return {"model": model, "c": 256, "ctx": 512, "gain": 1.0}  # the plan is the default


def largest_penalty(model: str, machine: str, ctx: int = 512) -> tuple[int, int]:
    """The concurrency (>= 8) where the planner keeps tp=2 and forcing two replicas is predicted
    to cost the most."""
    cm = _core.CostModel(f"models/{model}/config.json", machine, "{}", None)
    forced = {}
    for c in (c for c in CONCURRENCY if c >= 8):
        r = planned(model, machine, c, ctx)
        if r is None or split_of(r) != "tp2 dp1":
            continue
        state = json.dumps({"contexts": [float(ctx)] * c})
        tp2, dp2 = (
            cm.cycle(json.dumps(dict(r["plan"], tp=tp, dp=2 // tp, pp=1)), state) for tp in (2, 1)
        )
        forced[c] = tp2 / dp2  # tokens/s, forced / default
    assert forced, f"{model}: no cell at context {ctx} keeps tp=2"
    return min(forced, key=forced.__getitem__), ctx


def choose(machine: str) -> dict[str, tuple[str, int, int]]:
    """PROTOCOL.md, "Choosing the points": (model, concurrency, context) per point."""
    first, second = sorted(
        (largest_gain(m, machine) for m in MODELS), key=lambda r: r["gain"], reverse=True
    )
    return {
        "primary": (first["model"], first["c"], first["ctx"]),
        "secondary": (second["model"], second["c"], second["ctx"]),
        "boundary": (first["model"], *largest_penalty(first["model"], machine)),
    }


# ------------------------------------------------------------------------------- launch files


def with_args(launch: dict, args: list[str], replicas: int, note: str) -> dict:
    """``launch`` with other engine arguments: a launch the planner did not choose."""
    out = {
        **launch,
        "args": args,
        "replicas": replicas,
        "devices_per_replica": 2 // replicas,
        "provenance": {**launch["provenance"], "note": note},
    }
    serve.validate(out)
    return out


def formats(default: dict) -> list[str]:
    """The default launch's arguments after the tensor-parallel pair."""
    assert default["args"][0] == "--tensor-parallel-size", default["args"]
    return default["args"][2:]


def one_card(default: dict, c: int, replicas: int, note: str) -> dict:
    """One-card engines (tp 1) with half the clients each."""
    args = ["--tensor-parallel-size", "1", "--max-num-seqs", str(c // 2), *formats(default)]
    return with_args(default, args, replicas, note)


def controls(default: dict, c: int) -> dict[str, dict]:
    """PROTOCOL.md, "Controls": descriptive launches at the primary point."""
    tp = ["--tensor-parallel-size", "1", "--data-parallel-size", "2"]
    return {
        "k_frontend": with_args(
            default,
            [*tp, "--max-num-seqs", str(c // 2), *formats(default)],
            1,
            "control: vLLM's own data parallel in one server",
        ),
        "k_budget": with_args(
            default,
            [*default["args"], "--max-num-batched-tokens", "4096"],
            1,
            "control: the default with twice the per-step token budget",
        ),
        "k_solo": one_card(default, c, 1, "control: one replica on one card, run at C/2"),
    }


def write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2) + "\n")


def freeze(out: Path, name: str, r: dict, arms: dict[str, dict]) -> None:
    """``<name>.plan.json`` (the file ``lamport plan -o`` writes) and one launch file per arm."""
    (out / f"{name}.plan.json").write_text(json.dumps(r["ir"], indent=2))
    for which, launch in arms.items():
        write_json(out / f"{name}.{which}.vllm.json", launch)


# ---------------------------------------------------------------------------------- forecasts


def sig(x: float) -> float:
    return float(f"{x:.6g}")


def flag(launch: dict, name: str, default: int) -> int:
    a = launch["args"]
    return int(a[a.index(name) + 1]) if name in a else default


def decode_only(cm, template: dict, launch: dict, c: int, ctx: int) -> float:
    """The planner's objective for ``launch``: tokens/s of one decode step at a full batch."""
    tp = flag(launch, "--tensor-parallel-size", 1)
    plan = dict(template, tp=tp, dp=launch["replicas"], pp=1)
    return c / cm.cycle(json.dumps(plan), json.dumps({"contexts": [float(ctx)] * c}))


def simulated(cm, template: dict, launch: dict, c: int, ctx: int, n: int) -> dict:
    """``lamport bench ab``'s closed loop in ``lamport.simulate``: C clients, C warm-up requests
    dropped, ``n`` counted, one instance per replica with its server's batch limits."""
    tp = flag(launch, "--tensor-parallel-size", 1)
    plan = json.dumps(dict(template, tp=tp, dp=1, pp=1))
    instances = [
        simulate.Instance(
            "colocated",
            plan,
            flag(launch, "--max-num-seqs", VLLM_MAX_SEQS),
            flag(launch, "--max-num-batched-tokens", VLLM_BATCHED_TOKENS),
            devices=tp,
        )
        for _ in range(launch["replicas"])
    ]
    reqs = [simulate.Req(0.0, ctx * 3 // 4, ctx // 4) for _ in range(c + n)]
    res = simulate.simulate(
        simulate.cached(cm.step_time), instances, reqs, concurrency=c, measure=slice(c, None)
    )
    counted = reqs[c:]
    assert res.completed == n, (res.completed, n)
    span = max(r.finish for r in counted) - min(r.arrival for r in counted)
    return {
        "output_tok_s": sig(sum(r.output for r in counted) / span),
        "tpot_mean_s": sig(res.tpot["mean"]),
        "ttft_p50_s": sig(res.ttft["p50"]),
    }


def hosts(machine: str, tmp: str) -> dict[str, str]:
    """The machine file of each kind of Kaggle host: as committed (the cards reach each other
    directly), and with the link measured where they cannot and vLLM falls back to NCCL."""
    link = json.loads((HERE / "smoke/link-no-p2p.json").read_text())["nccl"]
    doc = yaml.safe_load(Path(machine).read_text())
    doc["topology"][0].update(
        bytes_per_s=round(link["beta_bytes_per_s"]), hop_ns=round(link["alpha_s"] * 1e9)
    )
    path = Path(tmp) / "no-p2p.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return {"p2p": machine, "no_p2p": str(path)}


def requests(point: str, c: int) -> int:
    """Counted requests per arm: ``5 x C``, ``bench ab``'s default, and at least 320 at the
    boundary point. The pilot counts ``2 x C``."""
    return {"pilot": 2 * c, "boundary": max(5 * c, 320)}.get(point, 5 * c)


def forecasts(
    point: str,
    model: str,
    machines: dict[str, str],
    c: int,
    ctx: int,
    arms: dict,
    extra: dict,
) -> dict:
    """PROTOCOL.md, "Forecasts": per kind of host and planner, for both arms and for the
    controls in ``extra`` (name -> (launch, concurrency))."""
    template = planned(model, machines["p2p"], c, ctx)["plan"]
    out: dict = {}
    for host, machine in machines.items():
        for name, calib in (("uncalibrated", None), ("calibrated", str(HERE / CALIB))):
            cm = _core.CostModel(f"models/{model}/config.json", machine, "{}", calib)
            r = planned(model, machine, c, ctx, calib)
            if calib is None:
                assert split_of(r) == split_of(planned(model, machines["p2p"], c, ctx)), (
                    "the plan depends on the host"
                )
            dec = {k: decode_only(cm, template, v, c, ctx) for k, v in arms.items()}
            sim = {
                k: simulated(cm, template, v, c, ctx, requests(point, c)) for k, v in arms.items()
            }
            bound = r["ir"]["provenance"]["bound"]["tpot_bound_s"]
            out.setdefault(host, {})[name] = {
                "planner_split": split_of(r),
                "decode_only": {
                    "baseline_tok_s": sig(dec["baseline"]),
                    "plan_tok_s": sig(dec["plan"]),
                    "ratio": sig(dec["plan"] / dec["baseline"]),
                },
                "simulated": {
                    **sim,
                    "ratio": {k: sig(sim["plan"][k] / sim["baseline"][k]) for k in sim["plan"]},
                },
                "controls": {
                    k: {
                        "concurrency": n,
                        **simulated(cm, template, v, n, ctx, requests(point, n)),
                    }
                    for k, (v, n) in extra.items()
                },
                "bound": {"tpot_s": sig(bound), "tok_s": sig(c / bound)},
            }
    return out


# ---------------------------------------------------------------------------------- schedules


def runs(specs: list[tuple]) -> list[dict]:
    """[(run, kind, point, order, baseline file, plan file, concurrency)] as schedule entries.
    ``baseline`` and ``plan`` are the arms' true roles; order R launches the plan first."""
    return [
        {
            "run": run,
            "kind": kind,
            "point": point,
            "order": order,
            "baseline": base,
            "plan": plan,
            "concurrency": c,
            "requests": requests(point, c),
            "seed": SEED + i,
        }
        for i, (run, kind, point, order, base, plan, c) in enumerate(specs)
    ]


def schedules(c: dict[str, int]) -> dict[str, list[dict]]:
    """PROTOCOL.md, "Sessions and schedules", from each point's concurrency."""

    def arm(point: str, kind: str, run: str, order: str = "F") -> tuple:
        plan = {"boundary": "boundary.forced"}.get(point, f"{point}.plan")
        if kind == "aa":
            plan = f"{point}.default"
        return (run, kind, point, order, f"{point}.default", plan, c[point])

    def control(name: str, order: str) -> tuple:
        n = c["primary"] // 2 if name == "k_solo" else c["primary"]
        return (
            f"{name}_{order.lower()}",
            "control",
            "primary",
            order,
            "primary.default",
            f"primary.{name}",
            n,
        )

    def pairs(point: str, prefix: str, orders: str, start: int = 1) -> list[tuple]:
        return [arm(point, "pair", f"{prefix}{i}", o) for i, o in enumerate(orders, start)]

    a = [
        arm("primary", "prime", "prime_primary"),
        arm("primary", "aa", "aa1"),
        *pairs("primary", "p", "FRRF"),
        arm("primary", "aa", "aa2"),
        *pairs("primary", "p", "RFFR", 5),
        arm("primary", "aa", "aa3"),
    ]
    b = [
        arm("secondary", "prime", "prime_secondary"),
        arm("boundary", "prime", "prime_boundary"),
        arm("secondary", "aa", "aa1"),
        *pairs("secondary", "s", "FRRF"),
        *pairs("boundary", "b", "FRRF"),
        arm("secondary", "aa", "aa2"),
    ]
    names = ("k_frontend", "k_budget", "k_solo")
    d = [
        arm("primary", "prime", "prime_primary"),
        arm("primary", "aa", "aa1"),
        *pairs("primary", "d", "F"),
        *(control(n, "F") for n in names),
        *(control(n, "R") for n in reversed(names)),
        *pairs("primary", "d", "R", 2),
        arm("primary", "aa", "aa2"),
    ]
    return {"A": runs(a), "B": runs(b), "C": runs(a), "D": runs(d)}


def pilot_schedule(c: int) -> list[dict]:
    d = "pilot.default"
    specs = [
        ("prime_pilot", "prime", "pilot", "F", d, "pilot.plan", c),
        ("aa1", "aa", "pilot", "F", d, d, c),
        ("f1", "pair", "pilot", "F", d, "pilot.plan", c),
        ("r1", "pair", "pilot", "R", d, "pilot.plan", c),
        *(
            (f"{n}_f", "control", "pilot", "F", d, f"pilot.{n}", c // 2 if n == "k_solo" else c)
            for n in ("k_frontend", "k_budget", "k_solo")
        ),
    ]
    return runs(specs)


# ------------------------------------------------------------------------------------- writing


def point_entry(model: str, c: int, ctx: int) -> dict:
    return {
        "model": REPOS[model],
        "concurrency": c,
        "prompt_tokens": ctx * 3 // 4,
        "output_tokens": ctx // 4,
    }


def write(machine: str, out: Path = HERE) -> None:
    """Apply the protocol's choice of points and write what the runner needs."""
    points = {}
    with tempfile.TemporaryDirectory() as tmp:
        machines = hosts(machine, tmp)
        for name, (model, c, ctx) in choose(machine).items():
            r = planned(model, machine, c, ctx)
            chosen = r["launch"]["vllm"]
            default = bench.baseline_launch(chosen)
            if name == "boundary":
                other = one_card(default, c, 2, "forced: Lamport keeps tp=2 at this cell")
                files = {"default": default, "forced": other}
            else:
                other = chosen
                files = {"plan": other, "default": default}
            extra = {}
            if name == "primary":
                ks = controls(default, c)
                files.update(ks)
                # no forecast for k_frontend: the simulator has no notion of front ends
                extra = {"k_budget": (ks["k_budget"], c), "k_solo": (ks["k_solo"], c // 2)}
            freeze(out, name, r, files)
            arms = {"baseline": default, "plan": other}
            f = forecasts(name, model, machines, c, ctx, arms, extra)
            points[name] = {**point_entry(model, c, ctx), "forecasts": f}
            print(
                name,
                model,
                c,
                ctx,
                split_of(r),
                "decode-only plan/default",
                {h: {k: v["decode_only"]["ratio"] for k, v in x.items()} for h, x in f.items()},
                flush=True,
            )
    cfg = {
        "seed": SEED,
        "points": points,
        "schedules": schedules({k: p["concurrency"] for k, p in points.items()}),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")


def write_pilot(machine: str, out: Path = HERE) -> None:
    c, ctx = 256, 512
    r = planned(PILOT, machine, c, ctx)
    chosen = r["launch"]["vllm"]
    assert split_of(r) == "tp1 dp2", "the pilot's plan arm should be two replicas"
    default = bench.baseline_launch(chosen)
    freeze(out, "pilot", r, {"plan": chosen, "default": default, **controls(default, c)})
    cfg = {
        "seed": SEED,
        "points": {"pilot": point_entry(PILOT, c, ctx)},
        "schedules": {"pilot": pilot_schedule(c)},
    }
    (out / "config.pilot.json").write_text(json.dumps(cfg, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--machine", default="machines/t4x2-pcie-fp16.yaml")
    ap.add_argument("--calibration")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE, help="where --write and --pilot write")
    ap.add_argument("models", nargs="*", default=MODELS)
    a = ap.parse_args()
    if a.write:
        write(a.machine, a.out)
    if a.pilot:
        write_pilot(a.machine, a.out)
    if a.write or a.pilot:
        return
    for model in a.models:
        print(f"\n{model}: split chosen (predicted tokens/s, plan / tp=2)\n")
        print("| C \\ context |", " | ".join(map(str, CONTEXT)), "|")
        print("|---|" + "---|" * len(CONTEXT))
        for c in CONCURRENCY:
            cells = []
            for ctx in CONTEXT:
                r = row(model, a.machine, c, ctx, a.calibration)
                if r is None:
                    cells.append("no fit")
                elif r["gain"] == 1.0 and (r["tp"], r["dp"]) == (2, 1):
                    cells.append("tp2")
                else:
                    cells.append(f"**tp{r['tp']} dp{r['dp']} ({r['gain']:.2f}x)**")
            print(f"| {c} |", " | ".join(cells), "|", flush=True)


if __name__ == "__main__":
    main()
