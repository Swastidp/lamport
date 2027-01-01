"""Run on the specified Mac. Save step timings and batch geometry only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from m4_grid import BLOCKS, CONFIG, GRIDS, STARTS, STEPS, WEIGHTS, order
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.utils import load_model


def verify_weights(root: Path) -> None:
    for filename, expected in (("config.json", CONFIG), ("model.safetensors", WEIGHTS)):
        with (root / filename).open("rb") as stream:
            digest = hashlib.sha256()
            for buf in iter(lambda: stream.read(8 << 20), b""):
                digest.update(buf)
        if digest.hexdigest() != expected:
            raise ValueError(f"wrong revision of {filename}")

    with (root / "model.safetensors").open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(n))
    header.pop("__metadata__", None)
    if len(header) != 310 or any(t["dtype"] != "BF16" for t in header.values()):
        raise ValueError("expected 310 BF16 tensors")
    if sum(math.prod(t["shape"]) for t in header.values()) != 1_720_574_976:
        raise ValueError("unexpected parameter count")


def check_power() -> None:
    if "AC Power" not in subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True):
        raise RuntimeError("run on AC power")


def machine() -> dict:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("one Metal GPU required")
    info = mx.device_info(mx.gpu)
    inventory = json.loads(
        subprocess.check_output(
            ["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"], timeout=45
        )
    )
    (gpu,) = (
        d for d in inventory["SPDisplaysDataType"] if d.get("sppci_model") == info["device_name"]
    )
    facts = dict(
        gpu=info["device_name"],
        cores=int(gpu["sppci_cores"]),
        count=mx.device_count(mx.gpu),
        memory=info["memory_size"],
        metal=gpu["spdisplays_mtlgpufamilysupport"],
        python=platform.python_version(),
        macos=platform.mac_ver()[0],
        build=subprocess.check_output(["/usr/bin/sw_vers", "-buildVersion"], text=True).strip(),
        mlx=version("mlx"),
        mlx_lm=version("mlx-lm"),
    )
    if (facts["gpu"], facts["cores"], facts["count"], facts["memory"]) != (
        "Apple M4 Pro",
        20,
        1,
        48 * 2**30,
    ):
        raise ValueError("wrong device")
    if facts["mlx"] != "0.32.5" or "4cfc647" not in facts["mlx_lm"]:
        raise ValueError("check MLX and MLX-LM versions")
    return facts


def check_kv(cache, batch, length, capacity):
    if len(cache) != 28:
        raise ValueError("wrong layer count")
    for layer in cache:
        if type(layer) is not KVCache or layer.offset != length or layer.step != 256:
            raise ValueError("unexpected cache type or offset")
        for arr in (layer.keys, layer.values):
            if arr.shape != (batch, 8, capacity, 128) or arr.dtype != mx.bfloat16:
                raise ValueError("unexpected KV shape or precision")


def step(model, ids, cache):
    logits = model(ids, cache=cache)
    token = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(token)
    return token


def decode(model, batch, length, steps, seed):
    # Pad nothing. Each row has its own deterministic input. Never decode text.
    prompt = (mx.arange(batch * length).reshape(batch, length) * 137 + seed) % 150_000
    cache = make_prompt_cache(model)
    for i in range(0, length - 1, 128):
        x = model.model(prompt[:, i : min(i + 128, length - 1)], cache=cache)
        mx.eval(x)
    token = step(model, prompt[:, -1:], cache)
    capacity = ((length + 255) // 256) * 256
    check_kv(cache, batch, length, capacity)
    mx.synchronize()
    t0 = time.perf_counter_ns()
    for _ in range(steps):
        token = step(model, token, cache)
    elapsed = time.perf_counter_ns() - t0
    check_kv(cache, batch, length + steps, capacity)
    if token.shape != (batch, 1) or elapsed <= 0:
        raise ValueError("unexpected token count or elapsed time")
    return dict(batch=batch, length=length, steps=steps, capacity=capacity, ns=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("split", choices=("smoke", *GRIDS))
    parser.add_argument("start", type=int, choices=range(STARTS))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check_power()
    system = machine()
    verify_weights(args.model)
    model, _ = load_model(args.model, strict=True, lazy=False, trust_remote_code=False)
    model.eval()
    mx.eval(model.parameters())
    if model.model.embed_tokens.weight.dtype != mx.bfloat16:
        raise ValueError("unexpected weight precision")
    decode(model, 8, 64, 16, 0)
    if args.split == "smoke":
        print("64-token input, 16 decode steps, cache checks passed", system)
        return
    with args.out.open("x", encoding="utf-8") as f:
        header = dict(
            start=args.start,
            split=args.split,
            system=system,
            weights=WEIGHTS,
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        print(json.dumps(header), file=f, flush=True)
        for block in range(BLOCKS):
            check_power()
            for batch, length in order(args.split, args.start, block):
                seed = 17 + (BLOCKS * args.start + block) * 8191
                row = decode(model, batch, length, STEPS, seed)
                print(json.dumps(dict(block=block, **row)), file=f, flush=True)
            print("complete", args.split, args.start, block, flush=True)
        check_power()


if __name__ == "__main__":
    main()
