"""Take the three captures, each in a new interpreter, only on a quiet Mac on AC power.

Run with a Python that has MLX. Needs nothing else, so checks.py can test the gate anywhere.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
PRO = HERE.parent / "m4_pro_bf16"  # the kit this one adapts (#371)
# ponytail: one fixed threshold. An idle macOS desktop sits near 2; raise it only with evidence.
MAX_LOAD = 2.5
COOLDOWN_S = 30  # this Mac has no fan


def load_pro(name: str) -> ModuleType:
    """Import one M4 Pro module by path, since files here have the same names."""
    if str(PRO) not in sys.path:
        sys.path.append(str(PRO))  # they import `suite`
    spec = importlib.util.spec_from_file_location(f"m4_pro_{name}", PRO / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def conditions() -> dict[str, Any]:
    def pmset(*args: str) -> str:
        return subprocess.check_output(("/usr/bin/pmset", "-g", *args), text=True, timeout=45)

    # The first line of `pmset -g batt` names the power source. The rest has a battery id.
    power = pmset("batt").splitlines()[0].split("'")[1]
    low = [line.split()[1] for line in pmset().splitlines() if "lowpowermode" in line]
    warnings = [x for x in pmset("therm").splitlines() if x and not x.startswith("Note: No ")]
    return {
        "power": power,
        "low_power_mode": int(low[0]) if low else 0,
        "thermal_warning": bool(warnings),
        "load_1m": round(os.getloadavg()[0], 2),
    }


def refusal(c: dict[str, Any]) -> list[str]:
    """Why a capture must not start under these conditions. Empty means go."""
    reasons = []
    if c["power"] != "AC Power":
        reasons.append("not on AC power")
    if c["low_power_mode"]:
        reasons.append("Low Power Mode is on")
    if c["thermal_warning"]:
        reasons.append("macOS reports a thermal or performance warning (pmset -g therm)")
    if c["load_1m"] > MAX_LOAD:
        reasons.append(f"busy: 1-minute load {c['load_1m']} is over {MAX_LOAD}")
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, default=HERE, help="folder for raw-{0,1,2}.json")
    args = parser.parse_args()
    names = [f"raw-{i}.json" for i in range(3)]
    if existing := [n for n in names if (args.o / n).exists()]:
        raise SystemExit(f"refusing to overwrite {', '.join(existing)} in {args.o}")
    with TemporaryDirectory() as tmp:
        for i, name in enumerate(names):
            if i:
                time.sleep(COOLDOWN_S)
            if reasons := refusal(conditions()):
                raise SystemExit("refused, nothing saved: " + "; ".join(reasons))
            print(f"capture {i + 1} of {len(names)}", flush=True)
            subprocess.run(
                [sys.executable, str(HERE / "capture.py"), str(i), "-o", str(Path(tmp) / name)],
                check=True,
            )
        args.o.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.move(Path(tmp) / name, args.o / name)
    print(f"saved {', '.join(names)} to {args.o}")


if __name__ == "__main__":
    main()
