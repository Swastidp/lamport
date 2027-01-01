"""Shared design for the MLX recorder and the CPU-only replay."""

import itertools
import random

MODEL = "qwen3-1.7b-base"
MACHINE = "m4-pro-20-bf16"
WEIGHTS = "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841"
CONFIG = "1bb33a92c3548fbc68b889b490e810440435253598835bd71dff0396060c12db"
STEPS = 64
STARTS = 3
BLOCKS = 3
FIT = tuple(itertools.product((6, 10), (128, 384, 640)))
PRIMARY = tuple(itertools.product((7, 8, 9), (192, 320, 448, 576)))
BOUNDARY = ((5, 384), (11, 384))
GRIDS = {"fit": FIT, "test": PRIMARY + BOUNDARY}


def order(split: str, start: int, block: int) -> list[tuple[int, int]]:
    shapes = list(GRIDS[split])
    seed = (100 if split == "test" else 0) + start * BLOCKS + block
    random.Random(seed).shuffle(shapes)
    return shapes
