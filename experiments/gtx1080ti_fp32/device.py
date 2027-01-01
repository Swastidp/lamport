"""Small CUDA driver, NVRTC and cuBLAS interface for the resident FP32 experiment."""

from __future__ import annotations

import ctypes as c
import hashlib
import platform
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
Pointer = c.c_void_p
Int = c.c_int
UInt = c.c_uint
Bytes = c.c_size_t


def call(lib: Any, symbol: str, *args: Any) -> None:
    code = getattr(lib, symbol)(*args)
    if code != 0:
        raise RuntimeError(f"{symbol} returned {code}")


class Device:
    """Own one primary context and one non-blocking stream until process exit."""

    def __init__(self) -> None:
        self.driver = c.CDLL("libcuda.so.1")
        self.blas = c.CDLL("libcublas.so.12")
        self.rtc = c.CDLL("libnvrtc.so.12")
        self.cu("cuInit", 0)
        count = Int()
        self.cu("cuDeviceGetCount", c.byref(count))
        if count.value != 1:
            raise RuntimeError("expose exactly one device")
        name = c.create_string_buffer(128)
        self.cu("cuDeviceGetName", name, len(name), 0)
        major, minor = Int(), Int()
        self.cu("cuDeviceComputeCapability", c.byref(major), c.byref(minor), 0)
        if name.value != b"NVIDIA GeForce GTX 1080 Ti" or (major.value, minor.value) != (6, 1):
            raise RuntimeError("unexpected device")
        ctx = Pointer()
        self.cu("cuDevicePrimaryCtxRetain", c.byref(ctx), 0)
        self.cu("cuCtxSetCurrent", ctx)
        total, free, physical = Bytes(), Bytes(), Bytes()
        self.cu("cuDeviceTotalMem_v2", c.byref(physical), 0)
        self.cu("cuMemGetInfo_v2", c.byref(free), c.byref(total))
        if total.value != physical.value or not 0 < free.value <= total.value:
            raise RuntimeError("capacity disagreement")
        driver = Int()
        self.cu("cuDriverGetVersion", c.byref(driver))
        self.stream = Pointer()
        self.cu("cuStreamCreate", c.byref(self.stream), 1)
        self.handle = Pointer()
        call(self.blas, "cublasCreate_v2", c.byref(self.handle))
        self.cb("cublasSetStream_v2", self.stream)
        version = Int()
        self.cb("cublasGetVersion_v2", c.byref(version))
        x, y = Int(), Int()
        call(self.rtc, "nvrtcVersion", c.byref(x), c.byref(y))
        # Query only generic product metadata. Omit machine names and device identifiers.
        values = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .splitlines()
        )
        if len(values) != 1:
            raise RuntimeError("use a single-board host for the driver cross-check")
        model, release, mib, watts = [t.strip() for t in values[0].split(",")]
        if model != name.value.decode():
            raise RuntimeError("driver cross-check disagrees")
        self.meta = dict(
            device=model,
            architecture=[major.value, minor.value],
            devices=count.value,
            driver=release,
            driver_api=driver.value,
            cublas=version.value,
            nvrtc=[x.value, y.value],
            python=platform.python_version(),
            reported_MiB=int(mib),
            limit_W=float(watts),
            free_bytes=free.value,
            total_bytes=total.value,
            physical_bytes=physical.value,
        )
        self.module = Pointer()
        self.buffers: list[Pointer] = []
        self.functions: dict[str, Pointer] = {}

    def cu(self, name: str, *args: Any) -> None:
        call(self.driver, name, *args)

    def cb(self, name: str, *args: Any) -> None:
        call(self.blas, name, self.handle, *args)

    def compile(self, save: Path | None = None) -> None:
        code = (HERE / "kernels.cu").read_bytes()
        p = Pointer()
        call(self.rtc, "nvrtcCreateProgram", c.byref(p), code, b"kernels.cu", 0, None, None)
        options = [b"--gpu-architecture=sm_61", b"--std=c++14"]
        status = self.rtc.nvrtcCompileProgram(
            p, len(options), (c.c_char_p * len(options))(*options)
        )
        if status:
            n = Bytes()
            call(self.rtc, "nvrtcGetProgramLogSize", p, c.byref(n))
            log = c.create_string_buffer(n.value)
            call(self.rtc, "nvrtcGetProgramLog", p, log)
            raise RuntimeError(log.value.decode())
        size = Bytes()
        call(self.rtc, "nvrtcGetCUBINSize", p, c.byref(size))
        blob = c.create_string_buffer(size.value)
        call(self.rtc, "nvrtcGetCUBIN", p, blob)
        call(self.rtc, "nvrtcDestroyProgram", c.byref(p))
        self.meta["cubin_sha256"] = hashlib.sha256(blob.raw).hexdigest()
        if save is not None:
            save.write_bytes(blob.raw)
        self.cu("cuModuleLoadData", c.byref(self.module), blob)
        for name in ["fill", "read_only", "gqa64", "gqa128"]:
            f = Pointer()
            self.cu("cuModuleGetFunction", c.byref(f), self.module, name.encode())
            self.functions[name] = f

    def launch(self, name: str, grid: int, threads: int, shared: int, *args: Any) -> None:
        data = (Pointer * len(args))(*(c.addressof(a) for a in args))
        self.cu(
            "cuLaunchKernel",
            self.functions[name],
            grid,
            1,
            1,
            threads,
            1,
            1,
            shared,
            self.stream,
            data,
            None,
        )

    def buffer(self, size: int, seed: int | None = None) -> Pointer:
        x = Pointer()
        self.cu("cuMemAlloc_v2", c.byref(x), Bytes(4 * size))
        self.buffers.append(x)
        if seed is not None:
            self.launch("fill", (size + 255) // 256, 256, 0, x, UInt(size), UInt(seed))
        else:
            self.cu("cuMemsetD32Async", x, UInt(0x7FC00000), Bytes(size), self.stream)
        return x

    def clear(self) -> None:
        self.wait()
        for x in self.buffers:
            self.cu("cuMemFree_v2", x)
        self.buffers.clear()

    def wait(self) -> None:
        self.cu("cuStreamSynchronize", self.stream)

    def element(self, x: Pointer, index: int) -> float:
        v = c.c_float()
        self.cu("cuMemcpyDtoH_v2", c.byref(v), Pointer(x.value + 4 * index), Bytes(4))
        return float(v.value)

    def multiply(self, a: Pointer, b: Pointer, z: Pointer, m: int, k: int, n: int) -> None:
        # A[m,k] @ B[k,n] in row-major layout equals B.T @ A.T for cuBLAS.
        one, zero = c.c_float(1), c.c_float(0)
        self.cb("cublasSgemm_v2", 0, 0, n, m, k, c.byref(one), b, n, a, k, c.byref(zero), z, n)

    def measure(self, fn: Callable[[], None], copies: int, warm: int, samples: int) -> list[float]:
        fn()
        self.wait()
        graph, exe, start, end = Pointer(), Pointer(), Pointer(), Pointer()
        self.cu("cuStreamBeginCapture_v2", self.stream, 1)
        for _ in range(copies):
            fn()
        self.cu("cuStreamEndCapture", self.stream, c.byref(graph))
        self.cu("cuGraphInstantiateWithFlags", c.byref(exe), graph, c.c_ulonglong(0))
        self.cu("cuEventCreate", c.byref(start), 0)
        self.cu("cuEventCreate", c.byref(end), 0)
        for _ in range(warm):
            self.cu("cuGraphLaunch", exe, self.stream)
        self.wait()
        ms = []
        for _ in range(samples):
            self.cu("cuEventRecord", start, self.stream)
            self.cu("cuGraphLaunch", exe, self.stream)
            self.cu("cuEventRecord", end, self.stream)
            self.cu("cuEventSynchronize", end)
            t = c.c_float()
            self.cu("cuEventElapsedTime", c.byref(t), start, end)
            ms.append(float(t.value))
        for k in [start, end]:
            self.cu("cuEventDestroy_v2", k)
        self.cu("cuGraphExecDestroy", exe)
        self.cu("cuGraphDestroy", graph)
        return ms
