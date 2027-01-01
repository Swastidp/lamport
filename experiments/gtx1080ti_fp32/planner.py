"""Check the real Rust step, including memory and the first context over budget."""

from __future__ import annotations

import json
import math
from statistics import median

import yaml
from design import ARCH, LLAMA, QWEN, ROOT, Case, require
from lamport import _core
from replay import MACHINE, load, observations, prediction, validate_models


def step_checks() -> None:
    validate_models()
    profile = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
    fit = load("fit")
    ref = fit[0]["device"]
    ns = observations("fit", fit, ref) | observations("test", load("test"), ref)
    plan = json.dumps(
        {key: "fp32" for key in ("weight_format", "compute_format", "kv_format", "act_format")}
    )
    print("FP32 one-device plan. Times in microseconds for one layer.")
    print("model rows context, compute, read, step layer, sum of timed components, difference")
    for name, work in [
        (
            QWEN,
            [
                (16, 128, "decode_16", "qwen_context_128"),
                (16, 512, "decode_16", "attention_512"),
                (16, 2048, "decode_16", "qwen_context_2048"),
            ],
        ),
        (LLAMA, [(16, 512, "llama_decode_16", "llama_context_512")]),
    ]:
        path = ROOT / "models" / name / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        cm = _core.CostModel(str(path), str(MACHINE))

        def step(batch: int, ctx: int, model=cm) -> dict:
            return json.loads(model.step(plan, json.dumps({"contexts": [ctx] * batch})))

        for b, n, d, a in work:
            data = step(b, n)
            t = data["layers"][0]
            comp = prediction(profile, Case(d, "decode", b, name)) + prediction(
                profile, Case(a, "attention", b, name, n)
            )
            require(math.isclose(t["t_comp"] * 1e9, comp, rel_tol=1e-10), "compute accounting")
            require(data["feasible"], "does not fit")
            require(t["t_sync"] == 0 and t["t_cold"] == 0, "unexpected traffic")
            measured = median(ns[d]) + median(ns[a])
            modeled = t["t_layer"] * 1e9
            print(
                f"{name} {b} {n} {comp / 1000:.3f} {1e6 * t['t_read']:.3f} "
                f"{modeled / 1000:.3f} {measured / 1000:.3f} {modeled / measured - 1:+.2%}"
            )
        zero = step(16, 1)
        size = zero["capacity_limit"]["vram"]
        one = zero["capacity_used"]["vram"]
        _, _, _, kv, width = ARCH[name]
        stride = 16 * config["num_hidden_layers"] * 2 * kv * width * 4
        last = 1 + int((size - one) // stride)
        low = step(16, last)
        high = step(16, last + 1)
        before = low["capacity_used"]["vram"]
        after = high["capacity_used"]["vram"]
        require(low["feasible"] and not high["feasible"], "wrong budget boundary")
        require(before <= size < after and after - before == stride, "KV stride")
        print(
            f"planner limit {size:.0f} bytes, contexts {last} and {last + 1}, "
            f"used {before:.0f} and {after:.0f}, increment {stride}"
        )
        print("modeled layer time for 4, 16 and 32 decode rows at 512 positions")
        for batch in (4, 16, 32):
            data = step(batch, 512)
            first = data["layers"][0]
            print(
                f"{name} {batch} compute {first['t_comp'] * 1e6:.3f}, "
                f"read {first['t_read'] * 1e6:.3f}, layer {first['t_layer'] * 1e6:.3f}"
            )


if __name__ == "__main__":
    step_checks()
