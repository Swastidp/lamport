"""Write machines/m4-8-bf16.yaml from raw-{0,1,2}.json. No figure is typed by hand."""

# ruff: noqa: E501  # the YAML template keeps each ref on one line

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from replay import HERE, MACHINE, profile, reduce_capture
from run import refusal


def render(host: dict[str, Any], values: dict[str, Any], day: str, label: str = "") -> str:
    raw = "experiments/m4_bf16/raw-{0,1,2}.json"
    eff = ", ".join(f"{k}: {v}" for k, v in values["efficiency"].items())
    return f"""\
# Single-device BF16 resident profile. Recompute via experiments/m4_bf16/replay.py.
# Method and layout follow machines/m4-pro-20-bf16.yaml (#371).
schema: machine-v1
name: {MACHINE}
description: "{label}Apple M4, 8 GPU cores, 16 GiB unified memory. MLX BF16 resident working set."
cost_kind: layerwise
device_count: 1
device:
  paths:
    - id: unified_bus
      read_bytes_per_s: {float(values["read_bytes_per_s"])}
      source:
        ref: "{raw}, read-512. Logical input bytes of a 512 MiB FP32 reduction per synchronized wall second, median of three process medians."
        confidence: measured
  tiers:
    - name: unified
      kind: lpddr
      path: unified_bus
      capacity_bytes: {host["recommended"]}
      kv_formats: [bf16]
      uses: [weights, kv, scratch]
      source:
        ref: "{raw}, host.recommended from mlx.core.device_info. The Metal working set budget is shared by weights, KV and scratch. host.memory_size and host.hw_memsize both report {host["memory_size"]} physical bytes."
        confidence: measured
  compute:
    peak_flops_per_s: {{bf16: {values["peak_flops_per_s"]}}}
    efficiency: {{{eff}}}
    source:
      ref: "{raw} and replay.py. Best achieved dense BF16 rate ({values["peak_case"]}). Efficiencies are aggregate useful FLOP/s divided by that rate for decode-*, prefill-* and attention-* respectively."
      confidence: measured
topology:
  - level: package
    devices: 1
    bytes_per_s: 0
    hop_ns: 0
    source:
      ref: "{raw}, host.gpu_count from mx.device_count(mx.gpu). One visible GPU, no inter-device traffic or hops."
      confidence: measured
capabilities:
  hal_level: 0
  decode_from_host: false
source:
  ref: "experiments/m4_bf16/README.md, capture.py and {raw}. MLX {host["mlx"]} on macOS {host["os"]} ({host["build"]}), {host["model"]}. Measured {day}. One GPU and one resident tier, no distinct host tier or offload."
  confidence: measured
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE)
    parser.add_argument("-o", type=Path, default=HERE.parents[1] / "machines" / (MACHINE + ".yaml"))
    parser.add_argument(
        "--dry-run", action="store_true", help="accept captures that fail the gate, and label it"
    )
    args = parser.parse_args()
    host, times = reduce_capture(args.raw)
    docs = [json.loads((args.raw / f"raw-{i}.json").read_text(encoding="utf-8")) for i in range(3)]
    bad = [r for d in docs for r in refusal(d["conditions"])]
    if bad and not args.dry_run:
        raise SystemExit("captures not usable: " + "; ".join(sorted(set(bad))))
    label = "DRY RUN, NOT DATA. " if args.dry_run else ""
    text = render(host, profile(times), docs[0]["start_utc"][:10], label)
    args.o.write_text(text, encoding="utf-8")
    print(f"wrote {args.o}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enable the checks")
    main()
