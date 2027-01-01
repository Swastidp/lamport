"""Recompute the machine and the transfer table without a CUDA installation."""

from __future__ import annotations

import argparse
import json
import math
from statistics import median
from typing import Any

import yaml
from design import ARCH, FIT, HERE, ROOT, SEEDS, TEST, Case, cases, check_row, require, sources

MACHINE = ROOT / "machines/gtx1080ti-fp32-1.yaml"
# NVIDIA, GeForce GTX 1080 Ti, Memory Specs. Link and scope in PROTOCOL.md.
RATED_BANDWIDTH = 484e9


def validate_models() -> None:
    for name, sizes in ARCH.items():
        raw = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
        dim = raw["hidden_size"]
        heads = raw["num_attention_heads"]
        width = raw.get("head_dim", dim // heads)
        require(
            sizes == (dim, raw["intermediate_size"], heads, raw["num_key_value_heads"], width), name
        )


def load(phase: str) -> list[dict[str, Any]]:
    return [json.loads((HERE / f"{phase}-{i}.json").read_text(encoding="utf-8")) for i in range(3)]


def observations(
    phase: str, group: list[dict[str, Any]], reference: dict[str, Any]
) -> dict[str, list[float]]:
    """Time per operation, ns. An SGEMM projection group has four products."""
    times: dict[str, list[float]] = {}
    hashes = sources()
    require(len(group) == 3 and len({r["started"] for r in group}) == 3, "independent captures")
    for i, doc in enumerate(group):
        seed = SEEDS[phase][i]
        require((doc["phase"], doc["session"], doc["seed"]) == (phase, i, seed), "wrong session")
        require(doc["sources"] == hashes, "capture source changed")
        env = doc["device"]
        require(env["device"] == "NVIDIA GeForce GTX 1080 Ti" and env["devices"] == 1, "device")
        require(0 < env["free_bytes"] <= env["total_bytes"] == env["physical_bytes"], "capacity")
        require(
            {k: v for k, v in env.items() if k != "free_bytes"}
            == {k: v for k, v in reference.items() if k != "free_bytes"},
            "device or code mismatch",
        )
        for case, data in zip(cases(phase, i), doc["rows"], strict=True):
            check_row(case, seed, data)
            ns = median(data["graph_ms"]) * 1e6 / case.copies
            times.setdefault(case.key, []).append(ns)
    return times


def derive(times: dict[str, list[float]]) -> dict[str, float]:
    result = {item.kind: item.work() * 1e9 / median(times[item.key]) for item in FIT}
    require(all(math.isfinite(x) and x > 0 for x in result.values()), "nonpositive rate")
    require(
        all(result[c] <= result["reference"] for c in ("decode", "prefill", "attention")),
        "measurement above reference",
    )
    return result


def check_machine(
    data: dict[str, Any], rates: dict[str, float], group: list[dict[str, Any]]
) -> None:
    require(data["name"] == MACHINE.stem and data["device_count"] == 1, "machine name or count")
    device = data["device"]
    (link,) = device["paths"]
    (tier,) = device["tiers"]
    (level,) = data["topology"]
    comp = device["compute"]
    for block in (data, link, tier, comp, level):
        cite = block["source"]
        require(
            cite["confidence"] == "measured" and "fit-{0,1,2}.json" in cite["ref"],
            "missing measured source",
        )
    require((level["devices"], level["bytes_per_s"], level["hop_ns"]) == (1, 0, 0), "topology")
    require(float(link["read_bytes_per_s"]) == round(rates["read"]), "read rate")
    require(tier["capacity_bytes"] == min(v["device"]["total_bytes"] for v in group), "capacity")
    require(
        str(min(v["device"]["free_bytes"] for v in group)) in tier["source"]["ref"], "free memory"
    )
    require(tier["path"] == link["id"] and tier["kv_formats"] == ["fp32"], "tier scope")
    require(comp["peak_flops_per_s"] == {"fp32": round(rates["reference"])}, "reference")
    ratios = {
        k: round(rates[k] / rates["reference"], 8) for k in ("decode", "prefill", "attention")
    }
    require(comp["efficiency"] == ratios, "compute efficiency")
    require(data["capabilities"] == {"hal_level": 0, "decode_from_host": False}, "capabilities")


def prediction(machine: dict[str, Any], case: Case) -> float:
    device = machine["device"]
    if case.kind == "read":
        speed = device["paths"][0]["read_bytes_per_s"]
    else:
        comp = device["compute"]
        speed = comp["peak_flops_per_s"]["fp32"] * comp["efficiency"][case.kind]
    return case.work() * 1e9 / speed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-only", action="store_true", help="Validate and freeze before transfer")
    args = ap.parse_args()
    validate_models()
    fit = load("fit")
    profile = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
    ref = fit[0]["device"]
    times = observations("fit", fit, ref)
    rates = derive(times)
    check_machine(profile, rates, fit)
    print("fit operation, median time in us [session min, max], GB/s or TFLOP/s")
    for spec in FIT:
        ns = times[spec.key]
        unit = 1e9 if spec.kind == "read" else 1e12
        print(
            f"{spec.key:22s} {median(ns) / 1e3:10.3f} "
            f"[{min(ns) / 1e3:.3f}, {max(ns) / 1e3:.3f}] {rates[spec.kind] / unit:.5f}"
        )
    print(f"read / published bandwidth {rates['read'] / RATED_BANDWIDTH:.2%}")
    print(
        "capacity bytes",
        ref["total_bytes"],
        "minimum free",
        min(r["device"]["free_bytes"] for r in fit),
    )
    if args.fit_only:
        return
    heldout = observations("test", load("test"), ref)
    print("transfer operation, predicted and measured us [session min, max], signed error")
    errors = []
    for spec in TEST:
        expected = prediction(profile, spec)
        ns = heldout[spec.key]
        actual = median(ns)
        diff = expected / actual - 1
        errors.append(abs(diff))
        print(
            f"{spec.key:22s} {expected / 1e3:10.3f} {actual / 1e3:10.3f} "
            f"[{min(ns) / 1e3:.3f}, {max(ns) / 1e3:.3f}] {diff:+.2%}"
        )
    print(
        f"median absolute percentage error over {len(errors)} transfer cases {median(errors):.2%}"
    )


if __name__ == "__main__":
    main()
