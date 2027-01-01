"""CPU-only tests: the M4 Pro sensitivity tests on these samples, and the capture gate."""

from __future__ import annotations

import unittest

import replay  # noqa: F401  # first: the M4 Pro tests import from `replay` and must get this one
from run import MAX_LOAD, load_pro, refusal

ProfileTests = load_pro("checks").ProfileTests


class GateTests(unittest.TestCase):
    def test_gate(self) -> None:
        quiet = {"power": "AC Power", "low_power_mode": 0, "thermal_warning": False, "load_1m": 1.0}
        self.assertEqual(refusal(quiet), [])
        for key, value in (
            ("power", "Battery Power"),
            ("low_power_mode", 1),
            ("thermal_warning", True),
            ("load_1m", MAX_LOAD + 0.1),
        ):
            self.assertEqual(len(refusal(quiet | {key: value})), 1, key)


if __name__ == "__main__":
    unittest.main()
