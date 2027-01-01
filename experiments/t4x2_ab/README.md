# Lamport's plan against the engine default on two Tesla T4 (hackathon challenge 1)

**Results: none yet.** No scored session has been run. The pilot (pipeline only) has.

The comparison is fixed in [PROTOCOL.md](PROTOCOL.md). On Kaggle's two T4, vLLM 0.34.0 serves a
model either split across both cards (tensor parallel, the default) or as two replicas (Lamport's
plan). Prepared with AI assistance.

## Files

| File | What it is |
|---|---|
| `PROTOCOL.md` | Points, forecasts, schedules, void rules and analysis, fixed before any run |
| `gate.py` | Chooses the points and writes the launch files, `config.json` and the forecasts |
| `config.json`, `config.pilot.json` | Points, frozen forecasts and schedules |
| `<point>.<arm>.vllm.json`, `<point>.plan.json` | Launch files, and the planner's plan per point |
| `t4x2-pcie-fp16.vllm.calib.yaml` | Community single-T4 calibration, used as a sensitivity check |
| `run.py` | The Kaggle runner: guards, timeouts, telemetry |
| `publish.py` | Puts each result's arms right (`baseline` = default) |
| `push.sh` | Builds, pushes and fetches the Kaggle kernels |
| `check.py` | Applies the void rules and the analysis to a session |
| `linkprobe.py`, `smoke/` | The link measurement, and the runs made before the protocol was fixed |
| `sessions/` | Committed sessions. `pilot-1/` holds the pilot's small files only |
| `test_kit.py` | CPU-only tests, no network |

## Reproduce

From the repository root. `gate.py` and the tests need `lamport` built from source at `0d25d9a` (or
a newer main), not the v0.5.0 wheel: the planner differs.

```sh
python experiments/t4x2_ab/gate.py                   # the planner's grid
python experiments/t4x2_ab/gate.py --write --pilot   # must leave no diff
lamport check machines/t4x2-pcie-fp16.yaml
pytest -q experiments/t4x2_ab/test_kit.py
python experiments/t4x2_ab/check.py --selftest
```

On Kaggle (`KAGGLE_USERNAME` and a key in the environment). The sessions are `A` (scored), `B`
(secondary and boundary points), `C` (replication) and `D` (controls). A, B and C have an 11 h kernel
limit, D has 9 h:

```sh
experiments/t4x2_ab/push.sh pilot push
experiments/t4x2_ab/push.sh A push
experiments/t4x2_ab/push.sh A fetch 1
python experiments/t4x2_ab/check.py /tmp/lamport-t4x2-a/session-1/out
```
