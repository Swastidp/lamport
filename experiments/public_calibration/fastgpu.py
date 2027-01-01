"""Single-device FastGPU transfer check. See fastgpu.md for evidence and limits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import yaml
from lamport import _core, machine, public
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "calibrations/public"
CORPUS = PUBLIC / "corpus"
KIT = ROOT / "experiments/rtx4090x4_calib"
# Freeze the model sets with their fit digests. --check-fit rederives both.
FIT = {
    "a100x8-nvlink": (
        "14e7740a486d08ee560151aceff3ada0dfdfa7412fe08605ef31ee461d1d51c8",
        {"gemma-4-26b-a4b", "llama-3.1-8b", "qwen3-32b", "qwen3.6-35b-a3b"},
    ),
    "h100x8-nvlink": (
        "1df3eba5439ed4b82b0914848aef85c4a9f1cee4867df5b003862b5d76be5b56",
        {"gpt-oss-120b", "llama-3.1-70b"},
    ),
    "rtx4090x4": (
        "2cb35417a2c9675263e094c0834ee38b4deb499f2bd5cc1bf52e142589727361",
        {"gpt-oss-20b"},
    ),
}


def check_fit(name: str) -> None:
    """Read the kit or reconstruct the usable public rows without tuning a model."""
    if name == "rtx4090x4":
        steps = json.loads((KIT / "ch2/steps-raw.json").read_text())
        fit = yaml.safe_load(_core.calibrate_fit(str(KIT / "measurements.yaml")))
        digest, models = fit["data_sha256"], {steps["model"].split("/")[-1]}
    else:
        from experiments.public_calibration import evaluate

        source = "inferencemax" if name == "h100x8-nvlink" else "serveroofline-a100-train"
        _, space, predictor = evaluate._predictor(name, "vllm")
        candidates = [
            p
            for p in public.load_corpus(CORPUS / f"{source}.yaml")
            if p.machine == name and p.engine == "vllm" and evaluate._decode(p)
        ]
        usable, _ = evaluate._usable(candidates, predictor, space)
        digest, models = public.corpus_sha256(usable), {p.model for p in usable}
    if (digest, models) != FIT[name]:
        raise ValueError(f"{name}: cannot establish the fitted model set")


def forecast(pr: public.Predictor, p: public.Point) -> float | None:
    try:
        result = pr.predict(p, np.zeros(0))
    except ValueError as error:
        if str(error) != f"{p.id}: configuration does not fit on {p.machine}":
            raise
        return None
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{p.id}: invalid prediction")
    return result


def closed_loop(p: public.Point, path: Path | None) -> dict[str, float]:
    """Same event simulator as serving.py, with this client's actual lengths and request count."""
    from experiments.public_calibration.fastgpu_source import REQUESTS

    config = ROOT / "models" / p.model / "config.json"
    profile = ROOT / f"machines/{p.machine}.yaml"
    base = machine.load(profile).data
    model = _core.CostModel(str(config), str(profile), "{}", str(path) if path else None)
    # Inferred API-server defaults in vLLM 22b45754a. See fastgpu.md.
    budget = {"a100x8-nvlink": 2048, "h100x8-nvlink": 8192, "rtx4090x4": 2048}
    instance = sim.Instance(
        "colocated",
        public._plan(p, public.space(base, ()).tier),
        256,
        budget[p.machine],
        expert_popularity=public.expert_popularity(ROOT, base, p),
    )
    requests = [sim.Req(0.0, p.isl, p.osl) for _ in range(REQUESTS[p.concurrency])]
    result = sim.simulate(
        sim.cached(model.step_time), [instance], requests, concurrency=p.concurrency
    )
    if any(r.finish is None or r.generated != p.osl or r.rejected for r in requests):
        raise ValueError(f"{p.id}: incomplete simulation")
    duration = max(r.finish or 0.0 for r in requests) - min(r.arrival for r in requests)
    values = {
        "tpot": result.tpot["p50"],
        "ttft": result.ttft["p50"],
        "throughput": p.osl * len(requests) / duration,
    }
    if any(not math.isfinite(x) or x <= 0 for x in values.values()):
        raise ValueError(f"{p.id}: invalid simulation")
    return values


def predictions(points: list[public.Point], verify: bool):
    """Yield a static and a time-resolved prediction for every reported measurement."""
    from experiments.hackathon.score import _FilePredictor

    predictors = {}
    loads = defaultdict(dict)
    for p in points:
        load = loads[p.machine, p.model, p.concurrency]
        if p.metric in load:
            raise ValueError(f"{p.id}: duplicate load and metric")
        load[p.metric] = p

    for (name, model, _), load in loads.items():
        if set(load) != {"throughput", "ttft", "tpot"}:
            raise ValueError("expected three metrics per load")
        digest, models = FIT[name]
        directory = KIT if name == "rtx4090x4" else PUBLIC
        path = directory / f"{name}.vllm.calib.yaml"
        if name not in predictors:
            if verify:
                check_fit(name)
            if yaml.safe_load(path.read_text())["data_sha256"] != digest:
                raise ValueError(f"{name}: calibration inputs changed")
            base = machine.load(ROOT / f"machines/{name}.yaml").data
            predictors[name] = (_FilePredictor(base, None, name), _FilePredictor(base, path, name))
        events = [closed_loop(load["tpot"], cal) for cal in (None, path)]
        for metric, p in load.items():
            static = [forecast(pr, p) for pr in predictors[name]]
            dynamic = [event[metric] for event in events]
            yield p, model in models, static, dynamic


def replay(points: list[public.Point], verify: bool) -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("method", "id", "model_in_fit", "observed", "stock", "calibrated", "stock_pct", "cal_pct")
    )
    groups = defaultdict(list)
    for p, seen, static, dynamic in predictions(points, verify):
        for method, (stock, cal) in (("static", static), ("simulation", dynamic)):
            errors = None
            if stock is not None and cal is not None:
                errors = (100 * (stock / p.value - 1), 100 * (cal / p.value - 1))
            writer.writerow((method, p.id, seen, p.value, stock, cal, *(errors or (None, None))))
            for group in ("all", p.machine, "seen" if seen else "unseen", f"{p.machine}/{p.model}"):
                groups[method, p.metric, group].append(errors)
            if method == "simulation":
                subset = "static_miss" if None in static else "paired"
                groups[method, p.metric, subset].append(errors)

    print("method metric group paired/total median_abs_pct(stock cal) cal_worse", file=sys.stderr)
    for (method, metric, label), runs in sorted(groups.items()):
        pairs = [(abs(pair[0]), abs(pair[1])) for pair in runs if pair is not None]
        medians = " ".join(f"{median(values):.2f}" for values in zip(*pairs, strict=True))
        print(
            method,
            metric,
            label,
            f"{len(pairs)}/{len(runs)}",
            medians,
            sum(b > a for a, b in pairs),
            file=sys.stderr,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-fit", action="store_true", help="verify fit input provenance")
    sys.path.insert(0, str(ROOT))
    replay(public.load_corpus(CORPUS / "fastgpu-test.yaml"), parser.parse_args().check_fit)
