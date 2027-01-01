"""Rebuild the validation corpus from the pinned FastGPU dataset. See fastgpu.md."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

DATASET = "https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks"
REV = "c55d7ab7e7c831807c8ae7283cf57fbb9e465abf"
CSV = "llm-serving-gpu-benchmarks.csv"
HASHES = {
    "README.md": "7f56c25b522c8d6a4f46ffcee1abfc49a0f3316fddc04acb330f60a88bb5cb91",
    "code/time_serving.py": "468c8cd9f72c324cb654d3a9a6d8f423525915325e1d1bee2d9377139db19382",
    "raw/A100-80GB.jsonl": "b9445433dfc8bc8de6a5866ec5a6267381918f4203ae8cebf19c182ab1b41b9d",
    "raw/H100-SXM.jsonl": "47f528f01514eb4a56219748e794339633024eb8e6a24d5f7e53d81eb8d1245b",
    "raw/RTX-4090.jsonl": "b74b497060f072e9f15e358003010e1d9deb62aa562c22f1129bb78c1328c2a8",
    "raw/RTX-5090.jsonl": "59d5b9f9c00e373285039bae9ff68a3a3343b3c98e1923999027b5daced58ec3",
    "raw/RTX-PRO-6000.jsonl": "f0215a9e15012b0e475faddbf5ec6790b43de57c34a1b26091c55f31b62f205a",
    CSV: "be742d7e259c884a531737718d69470cf9536fe5f49a41d0cfab9b2eff7639e1",
}
CARDS = {
    "A100-80GB": ("NVIDIA A100-SXM4-80GB", "a100x8-nvlink"),
    "H100-SXM": ("NVIDIA H100 80GB HBM3", "h100x8-nvlink"),
    "RTX-4090": ("NVIDIA GeForce RTX 4090", "rtx4090x4"),
    "RTX-5090": ("NVIDIA GeForce RTX 5090", None),
    "RTX-PRO-6000": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", None),
}
# Local architecture, non-expert weights, expert weights, KV cache, CSV format.
MODELS = {
    "openai/gpt-oss-20b": ("gpt-oss-20b", "bf16", "mxfp4", "bf16", "MXFP4"),
    "openai/gpt-oss-120b": ("gpt-oss-120b", "bf16", "mxfp4", "bf16", "MXFP4"),
    "Qwen/Qwen3-8B-FP8": ("qwen3-8b", "fp8", None, "bf16", "FP8"),
    "Qwen/Qwen3-32B-AWQ": ("qwen3-32b", "int4", None, "fp16", "4-bit AWQ"),
}
REQUESTS = {1: 5, 16: 48, 64: 192, 256: 512}
MEASURES = {"tpot": "ms_per_token", "ttft": "ttft_ms", "throughput": "out_tok_s"}
FIELDS = {
    "requests": "requests_timed",
    "seconds": "seconds_timed",
    "ttft_ms": "first_token_ms",
    "ms_per_token": "ms_between_tokens",
    "out_tok_s": "output_tokens_per_second",
}
DATE = "2026-12-26"
Row = dict[str, Any]
Key = tuple[str, str, int]


def audit(r: Row) -> None:
    """Necessary conditions using only the displayed precision and timer contract."""
    n = REQUESTS[r["users"]]
    if (r["requests"], r["failed"], r["in_tokens"], r["out_tokens"]) != (n, 0, 1024 * n, 512 * n):
        raise ValueError("incomplete load or inconsistent token totals")
    if any(not math.isfinite(r[k]) or r[k] <= 0 for k in FIELDS):
        raise ValueError("invalid measurement")
    # Intersect the two rounding intervals for the wall clock.
    rate = r["out_tok_s"]
    if rate <= 0.05:
        raise ValueError("output rate below timer precision")
    low = max(r["seconds"] - 0.005, 512 * n / (rate + 0.05))
    high = min(r["seconds"] + 0.005, 512 * n / (rate - 0.05))
    if low > high:
        raise ValueError("duration disagrees with output rate")
    # For nonnegative samples with median m, sum >= (floor(n/2)+1)*m,
    # including an even n with the two middle samples averaged.
    ttft = max(0, r["ttft_ms"] - 0.5)
    tpot = max(0, r["ms_per_token"] - 0.005)
    minimum_ms = (n // 2 + 1) * (ttft + 511 * tpot)
    if minimum_ms > 1000 * r["users"] * high:
        raise ValueError("latencies exceed available client time")


def check_csv(path: Path, runs: dict[Key, Row]) -> None:
    remaining = runs.copy()
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model_repo"]
            key = (row["gpu"].replace(" ", "-"), model, int(row["users_at_once"]))
            r = remaining.pop(key, None)
            if r is None or any(r[k] != float(row[v]) for k, v in FIELDS.items()):
                raise ValueError(f"{key}: CSV duplicate or mismatch")
            if r["watts"] != float(row["average_watts"]) or round(1000 / r["ms_per_token"]) != int(
                row["tokens_per_second_per_user"]
            ):
                raise ValueError(f"{key}: inconsistent CSV power or user rate")
            if row["measured_on"] != DATE or (
                model in MODELS and row["format"] != MODELS[model][4]
            ):
                raise ValueError(f"{key}: check date and weight format")
    # These runs are in the publisher's raw file only. No 5090 profile here.
    if set(remaining) != {("RTX-5090", "RedHatAI/Qwen4-35B-A3B-NVFP4", c) for c in REQUESTS}:
        raise ValueError("unexpected CSV omissions")


def build(root: Path) -> Row:
    for name, digest in HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: expected FastGPU revision {REV}")
    runs: dict[Key, Row] = {}
    events: Counter[str] = Counter()
    points = []
    for tag, (card, machine) in CARDS.items():
        name = f"raw/{tag}.jsonl"
        lines = (root / name).read_text(encoding="utf-8").splitlines()
        header, *records = [json.loads(line) for line in lines]
        if header["card"] != card or header["vllm"] != "0.36.0rc1.dev845+g22b45754a":
            raise ValueError(f"{tag}: unexpected hardware or engine")
        source = dict(
            url=f"{DATASET}/blob/{REV}/{name}",
            kind="open-benchmark",
            date=DATE,
            evidence="raw-file",
        )
        cache = {}
        for i, r in enumerate(records, 2):
            if "note" in r:
                match = re.search(r"GPU KV cache size: ([0-9,]+) tokens", r["note"])
                if not match or r["model"] in cache:
                    raise ValueError(f"{tag}:{i}: ambiguous server note")
                cache[r["model"]] = (i, int(match[1].replace(",", "")))
        for i, r in enumerate(records, 2):
            (kind,) = (k for k in ("note", "error", "skipped", "finished", "requests") if k in r)
            if kind != "requests":
                events[kind] += 1
                continue
            audit(r)
            repo, c = r["model"], r["users"]
            key = tag, repo, c
            if key in runs:
                raise ValueError(f"{key}: duplicate load")
            runs[key] = r
            if not machine or repo not in MODELS:
                events["unmapped_machine" if not machine else "unmapped_model"] += 1
                continue
            note, tokens = cache[repo]
            if note <= i or r["extra"]:
                raise ValueError(f"{key}: check launch arguments")
            model, weights, experts, kv, _ = MODELS[repo]
            events["mapped_loads"] += 1
            for metric, field in MEASURES.items():
                throughput = metric == "throughput"
                points.append(
                    dict(
                        id=f"fastgpu-{tag.lower()}-{model}-c{c}-{metric}",
                        source=source,
                        engine="vllm",
                        engine_version=header["vllm"],
                        machine=machine,
                        model=model,
                        tp=1,
                        pp=1,
                        dp=1,
                        weight_format=weights,
                        expert_format=experts,
                        kv_format=kv,
                        metric=metric,
                        statistic="mean" if throughput else "median",
                        value=r[field],
                        unit="tok/s" if throughput else "ms",
                        concurrency=c,
                        isl=1024,
                        osl=512,
                        notes=(
                            f"{repo}, line {i}, {r['requests']} requests in {r['seconds']} s. "
                            f"Line {note} reports {tokens} KV tokens. Client cap only, "
                            "running batch unknown. Validation only."
                        ),
                    )
                )
    check_csv(root / CSV, runs)
    return {"audit": dict(events), "points": points}


if __name__ == "__main__":
    corpus = build(Path(sys.argv[1]))
    print("# Validation only. Derived from FastGPU, https://fastgpu.co/llm-tokens-per-second")
    print("# CC BY 4.0, https://creativecommons.org/licenses/by/4.0/")
    print("# Selected loads, mapped configurations, separated metrics and added source checks.")
    print("# See experiments/public_calibration/fastgpu.md for provenance and reproduction.")
    print(yaml.safe_dump(corpus, sort_keys=False, width=100), end="")
