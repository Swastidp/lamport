"""Dimensions, release order and independent scalar checks. Standard library only."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WARM = 3
SAMPLES = 21
FILES = ("PROTOCOL.md", "design.py", "device.py", "capture.py", "kernels.cu")
SEEDS = {"fit": (233, 941, 571), "test": (2953, 3533, 1889)}
QWEN = "qwen3-0.6b-base"
LLAMA = "llama-3.2-1b"
# Hidden width, intermediate width, query heads, KV heads, head width.
ARCH = {QWEN: (1024, 3072, 16, 8, 128), LLAMA: (2048, 8192, 32, 8, 64)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sources() -> dict[str, str]:
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in FILES}


@dataclass(frozen=True)
class Case:
    key: str
    kind: str
    size: int
    model: str = QWEN
    length: int = 0

    @property
    def copies(self) -> int:
        return 1 if self.kind == "reference" else 4

    def projections(self) -> list[tuple[int, int, int]]:
        if self.kind == "reference":
            return [(self.size,) * 3]
        x, mid, h, k, w = ARCH[self.model]
        return [
            (self.size, x, (h + 2 * k) * w),
            (self.size, h * w, x),
            (self.size, x, 2 * mid),
            (self.size, mid, x),
        ]

    def gqa(self) -> tuple[int, int, int, int, int]:
        _, _, heads, kv, width = ARCH[self.model]
        return self.size, heads, kv, self.length, width

    def work(self) -> int:
        if self.kind == "read":
            return self.size * 1024**2
        if self.kind == "attention":
            b, h, _, s, d = self.gqa()
            return 4 * b * h * s * d
        return sum(2 * m * k * n for m, k, n in self.projections())

    def shapes(self) -> list[list[int]]:
        if self.kind == "read":
            return [[self.work() // 4]]
        if self.kind == "attention":
            return [list(self.gqa())]
        return [list(v) for v in self.projections()]


FIT = (
    Case("read_512", "read", 512),
    Case("square", "reference", 4096),
    Case("decode_16", "decode", 16),
    Case("prefill_256", "prefill", 256),
    Case("attention_512", "attention", 16, QWEN, 512),
)
TEST = (
    Case("read_128", "read", 128),
    Case("read_256", "read", 256),
    Case("qwen_decode_4", "decode", 4),
    Case("qwen_decode_32", "decode", 32),
    Case("qwen_prefill_96", "prefill", 96),
    Case("qwen_prefill_512", "prefill", 512),
    Case("qwen_context_128", "attention", 16, QWEN, 128),
    Case("qwen_context_2048", "attention", 16, QWEN, 2048),
    Case("llama_decode_16", "decode", 16, LLAMA),
    Case("llama_prefill_256", "prefill", 256, LLAMA),
    Case("llama_context_512", "attention", 16, LLAMA, 512),
    Case("llama_context_1024", "attention", 8, LLAMA, 1024),
)
SMOKE = (
    Case("read", "read", 4),
    Case("sgemm", "reference", 128),
    Case("projection", "decode", 3),
    Case("head128", "attention", 2, QWEN, 137),
    Case("head64", "attention", 2, LLAMA, 95),
)


def cases(phase: str, index: int) -> tuple[Case, ...]:
    items = {"fit": FIT, "test": TEST, "smoke": SMOKE}[phase]
    if index == 1:
        return items[::-1]
    if index == 2:
        half = len(items) // 2
        return items[half:] + items[:half]
    require(index == 0, "session index")
    return items


def positions(size: int) -> tuple[int, ...]:
    return (0, size // 7, size // 2 + 1, size - 1)


def number(i: int, seed: int) -> int:
    """The input at position i expressed in sixteenths."""
    z = (1664525 * i + 1013904223 * seed) % (2**32)
    z = (z ^ (z >> 13)) * 747796405
    return ((z >> 28) % 16) - 8


def gqa_element(case: Case, seed: int, index: int) -> float:
    _, h, k, s, d = case.gqa()
    row, col = divmod(index, d)
    base = ((row // h) * k + (row % h) // (h // k)) * s * d
    q = [number(row * d + j, seed) for j in range(d)]
    scaled = []
    for i in range(s):
        offset = base + i * d
        dot = sum(a * number(offset + j, seed + 1) for j, a in enumerate(q))
        scaled.append(dot / (256 * math.sqrt(d)))
    top = max(scaled)
    weights = [math.exp(a - top) for a in scaled]
    return math.fsum(x * number(base + i * d + col, seed + 2) for i, x in enumerate(weights)) / (
        16 * math.fsum(weights)
    )


def check_values(case: Case, seed: int, results: list[list[float]]) -> float:
    ref = []
    if case.kind == "read":
        # Each block reads 4096 floats. Its eight warps write eight sums.
        columns = case.work() // (4 * 512)
        offsets = [(i // 8) * 4096 + (i % 8) * 128 for i in positions(columns)]
        ref.append(
            [
                sum(number(a + j * 1024 + x, seed) for j in range(4) for x in range(128)) / 16
                for a in offsets
            ]
        )
    elif case.kind == "attention":
        b, h, _, _, d = case.gqa()
        ref.append([gqa_element(case, seed, i) for i in positions(b * h * d)])
    else:
        for power, (m, k, n) in enumerate(case.projections()):
            stem = seed + 2 * power
            ref.append(
                [
                    sum(
                        number(i // n * k + j, stem) * number(j * n + i % n, stem + 1)
                        for j in range(k)
                    )
                    / 256
                    for i in positions(m * n)
                ]
            )
    errors = [
        abs(v - w) for a, b in zip(results, ref, strict=True) for v, w in zip(a, b, strict=True)
    ]
    tol = 1e-4 if case.kind == "attention" else 0.0
    require(all(math.isfinite(x) and x <= tol for x in errors), f"wrong output for {case.key}")
    return max(errors)


def check_row(case: Case, seed: int, data: dict[str, Any]) -> float:
    require(
        data["key"] == case.key
        and data["shape"] == case.shapes()
        and data["copies"] == case.copies,
        "different workload",
    )
    times = data["graph_ms"]
    require(
        len(times) == SAMPLES and all(math.isfinite(t) and t > 0 for t in times), "timing samples"
    )
    return check_values(case, seed, data["checks"])
