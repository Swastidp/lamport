"""Download (after asking), check, and run the whole measurement. Standard library only.

Start it with run.cmd. Everything lands in ./work next to this file, and running it again
continues where it stopped. It changes no driver, clock, power or system setting.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import collect

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
RESULTS = WORK / "results"
GGUF = WORK / "qwen3-06b-f16.gguf"
FROZEN_CODE = ["PROTOCOL.md", "downloads.json", "kit.py", "collect.py", "probe.py", "replay.py"]
MIN_DISK_BYTES = 8 * 1000**3
VC_DLLS = ("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll")
HASHED = ("fit.csv", "heldout.csv", "run.json")


def valid(path: Path, item: dict) -> bool:
    """Size and published hash: SHA-256, or git's blob SHA-1 for files kept in git."""
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "sha256" in item:
        digest, want = hashlib.sha256(), item["sha256"]
    else:
        digest, want = hashlib.sha1(b"blob %d\0" % item["size"]), item["git_sha1"]
    with path.open("rb") as f:
        while buf := f.read(4 * 1024**2):
            digest.update(buf)
    return digest.hexdigest() == want


def describe(files: list[dict]) -> None:
    for f in files:
        kind, value = ("sha256", f["sha256"]) if "sha256" in f else ("git-sha1", f["git_sha1"])
        print(f"{f['size']:>11} B  {kind} {value}\n               {f['url']}")
    print(f"\n{len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB")


def fetch(item: dict) -> None:
    dest = WORK / item["path"]
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    if have >= item["size"]:
        have = 0
    headers = {"User-Agent": "lamport-calibration-kit"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(item["url"], headers=headers)
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        part.open("ab" if response.status == 206 else "wb") as f,
    ):
        shutil.copyfileobj(response, f, 1024**2)
    if not valid(part, item):
        part.unlink()
        raise SystemExit(f"{item['path']}: size or hash mismatch, run again")
    part.replace(dest)


def check_prerequisites() -> None:
    """Stop before any download. Full System32 paths: this Python ships copies of its own."""
    if shutil.which("uv") is None:
        raise SystemExit("uv is not on PATH")
    system32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    for name in VC_DLLS:
        try:
            ctypes.WinDLL(str(system32 / name))
        except OSError:
            raise SystemExit(
                f"{name} does not load. Install the Microsoft Visual C++ Redistributable (x64), "
                "then run this again."
            ) from None


def download(files: list[dict], assume_yes: bool) -> None:
    print("checking files already downloaded ...", flush=True)
    wanted = [f for f in files if not valid(WORK / f["path"], f)]
    if not wanted:
        return
    describe(wanted)
    if shutil.disk_usage(HERE).free < MIN_DISK_BYTES:
        raise SystemExit("need 8 GB free on this drive")
    if not assume_yes and input(f"Download these into {WORK}? [y/N] ").strip().lower() != "y":
        raise SystemExit("nothing downloaded")
    for n, item in enumerate(wanted, 1):
        print(f"[{n}/{len(wanted)}] {item['path']}", flush=True)
        fetch(item)


def setup(files: list[dict]) -> tuple[Path, Path]:
    """Unpack the engine and install the pinned wheels offline. Returns (python, bench)."""
    engine = WORK / "engine"
    if not (engine / ".done").exists():
        for item in files:
            if item["group"] == "engine":
                with zipfile.ZipFile(WORK / item["path"]) as z:
                    z.extractall(engine)
        (engine / ".done").touch()
    bench = next(engine.rglob("llama-batched-bench.exe"), None)
    if bench is None:
        raise SystemExit("llama-batched-bench.exe is not in the engine zips")
    for dll in engine.rglob("*.dll"):  # the CUDA runtime must sit beside the executable
        if not (bench.parent / dll.name).exists():
            shutil.copy2(dll, bench.parent / dll.name)
    venv = WORK / "venv"
    python = venv / "Scripts" / "python.exe"
    if not (venv / ".done").exists():
        uv = shutil.which("uv")
        shutil.rmtree(venv, ignore_errors=True)
        subprocess.run([uv, "venv", "--python", sys.executable, str(venv)], check=True)
        wheels = [str(WORK / f["path"]) for f in files if f["group"] == "wheel"]
        cmd = [uv, "pip", "install", "--python", str(python), "--offline", "--no-deps", *wheels]
        subprocess.run(cmd, check=True)
        (venv / ".done").touch()
    return python, bench


def convert(python: Path) -> str:
    if not GGUF.exists():
        tmp = GGUF.with_suffix(".tmp")
        cmd = [str(python), "-B", str(WORK / "llama.cpp" / "convert_hf_to_gguf.py")]
        cmd += [str(WORK / "Qwen3-0.6B-Base"), "--outtype", "f16", "--outfile", str(tmp)]
        subprocess.run(cmd, check=True)
        tmp.replace(GGUF)
    return collect.sha256_file(GGUF)


def record_run(model_sha: str) -> None:
    """Pin the kit's own files and the model at first launch; refuse to mix versions."""
    path = RESULTS / "run.json"
    now = {
        "model_sha256": model_sha,
        "kit_sha256": {name: collect.sha256_file(HERE / name) for name in FROZEN_CODE},
    }
    if not path.exists():
        utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        text = json.dumps({"started_utc": utc, **now}, indent=2) + "\n"
        path.write_text(text, encoding="ascii", newline="\n")
    old = json.loads(path.read_text(encoding="ascii"))
    if any(old[key] != value for key, value in now.items()):
        raise SystemExit("kit or model changed since this run started; see PROTOCOL.md")
    print(path.read_text(encoding="ascii"))


def record_hashes() -> None:
    """Write hashes.json once, before any fit, and print it. Hashes only, never values."""
    path = RESULTS / "hashes.json"
    now = {name: collect.sha256_file(RESULTS / name) for name in HASHED}
    if not path.exists():
        path.write_text(json.dumps(now, indent=2) + "\n", encoding="ascii", newline="\n")
    if json.loads(path.read_text(encoding="ascii")) != now:
        raise SystemExit("results changed since hashes.json was written; see PROTOCOL.md")
    print(f"\nSHA-256, post on issue 33 before the fit ({path}):\n{path.read_text('ascii')}")


def record_failure(what: str) -> None:
    utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with (RESULTS / "failures.txt").open("a", encoding="ascii", newline="\n") as f:
        f.write(f"{utc} {what}\n")


def first_block(results: Path) -> int:
    """The first block that lacks either split (collect.py skips the half already there)."""
    done = []
    for split in collect.GRID:
        path = results / f"{split}.csv"
        if not path.exists():
            return 1
        with path.open(encoding="ascii", newline="") as f:
            done.append(max((int(r["block"]) for r in csv.DictReader(f)), default=0))
    return min(done) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print every download and stop")
    parser.add_argument("--yes", action="store_true", help="download without asking")
    args = parser.parse_args()
    files = json.loads((HERE / "downloads.json").read_text(encoding="ascii"))["files"]
    if args.list:
        describe(files)
        return
    if sys.platform != "win32":
        raise SystemExit("this kit measures on the Windows PC")
    check_prerequisites()
    # Keep caches and temporary files inside work/.
    for name, sub in [("TEMP", "tmp"), ("TMP", "tmp"), ("CUDA_CACHE_PATH", "cuda-cache"),
                      ("HF_HOME", "hf"), ("UV_CACHE_DIR", "uv-cache")]:  # fmt: skip
        (WORK / sub).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(WORK / sub)
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    # Keep the PC awake while this process lives; no setting is changed.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    RESULTS.mkdir(exist_ok=True)

    print("checking that the GPU is idle ...", flush=True)
    collect.wait_gpu_ready()
    download(files, args.yes)
    python, bench = setup(files)
    model_sha = convert(python)
    record_run(model_sha)

    probe = RESULTS / "probe.json"
    if not probe.exists():
        tmp = probe.with_suffix(".tmp")
        try:
            collect.wait_gpu_ready()
            with tmp.open("wb") as f:
                subprocess.run([str(python), "-B", str(HERE / "probe.py")], stdout=f, check=True)
        except (RuntimeError, subprocess.CalledProcessError):
            record_failure("probe")
            raise
        tmp.write_bytes(tmp.read_bytes().replace(b"\r\n", b"\n"))  # same bytes after a commit
        tmp.replace(probe)

    for block in range(first_block(RESULTS), collect.BLOCKS + 1):
        print(f"block {block} of {collect.BLOCKS}", flush=True)
        cmd = [str(python), "-B", str(HERE / "collect.py"), str(bench), str(GGUF), str(RESULTS)]
        try:
            subprocess.run([*cmd, str(block), "--expected-sha256", model_sha], check=True)
        except subprocess.CalledProcessError:
            record_failure(f"block {block}")
            raise SystemExit(
                "that launch failed and recorded nothing (see work\\results\\engine.log); "
                "run run.cmd again to continue"
            ) from None
    record_hashes()
    print(f"\nDone. Copy these back, without opening heldout.csv: {RESULTS}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        if RESULTS.is_dir():
            record_failure("Ctrl+C")
        raise SystemExit("stopped by Ctrl+C; run run.cmd again to continue") from None
