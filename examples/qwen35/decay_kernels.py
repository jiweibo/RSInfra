"""Optional device implementations. Only PyTorch allocates model-owned tensors."""

import ctypes as C
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
# IREE emits an internal (not stable) kernel ABI. Reject any other compiler output
# before passing device pointers. Keep the VMFB and PTX from the same invocation.
PTX_SHA256 = "2a97b3ae69e8bb7eb7b530687b90fe691d0e6831bcf13cf00b7644c14084045f"


def _command(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if result.returncode:
        raise RuntimeError(
            f"{cmd[0]} failed ({result.returncode}): {(result.stderr or result.stdout)[:800]}"
        )
    return result.stdout + result.stderr


def _cuda(out, evidence, *, source="decay", entry=b"rsi_state_decay", inputs=2, outputs=1):
    compiler = shutil.which("nvcc") or str(Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
    library = out / f"{source}.cubin"
    major, minor = torch.cuda.get_device_capability()
    cmd = [
        compiler,
        "-O2",
        "-lineinfo",
        "--cubin",
        f"-arch=sm_{major}{minor}",
        str(HERE / f"{source}.cu"),
        "-o",
        str(library),
    ]
    evidence["command"] = cmd
    _command(cmd)
    image = library.read_bytes()
    evidence["cubin_sha256"] = hashlib.sha256(image).hexdigest()
    return _driver(image, entry, 1024, 256, evidence, inputs=inputs, outputs=outputs)


def _iree(out, evidence):
    vmfb = out / "decay.vmfb"
    cmd = [
        "iree-compile",
        str(HERE / "decay.mlir"),
        "--iree-hal-target-backends=cuda",
        "--iree-cuda-target=sm_80",
        f"--iree-hal-dump-executable-files-to={out}",
        "-o",
        str(vmfb),
    ]
    evidence["command"] = cmd
    _command(cmd)
    (ptx_path,) = out.glob("*.ptx")
    ptx = ptx_path.read_bytes()
    evidence["ptx_sha256"] = hashlib.sha256(ptx).hexdigest()
    if evidence["ptx_sha256"] != PTX_SHA256:
        raise ValueError("IREE dispatch changed, revalidate the PTX ABI and launch geometry")
    # IREE 3.15's CUDA HAL manages a separate stream. Verify the complete VMFB
    # independently, then import that exact dispatch into the caller's stream.
    evidence["hal_check"] = _command(
        [
            "iree-run-module",
            "--device=cuda",
            f"--module={vmfb}",
            "--function=decay",
            "--input=1x16x128x128xf32=3",
            "--input=16xf32=2",
            "--expected_output=1x16x128x128xf32=6",
        ]
    )
    evidence["hal_exit"] = 0
    return _driver(ptx, b"decay_dispatch_0_elementwise_16x16384_f32", 2048, 32, evidence)


def _driver(image, entry, blocks, threads, evidence, *, inputs=2, outputs=1):
    lib = C.CDLL("libcuda.so.1")
    ptr, uint = C.c_void_p, C.c_uint
    lib.cuModuleLoadData.argtypes = [C.POINTER(ptr), C.c_char_p]
    lib.cuModuleGetFunction.argtypes = [C.POINTER(ptr), ptr, C.c_char_p]
    lib.cuLaunchKernel.argtypes = [ptr, *([uint] * 7), ptr, C.POINTER(ptr), ptr]
    module, kernel = ptr(), ptr()
    status = lib.cuModuleLoadData(C.byref(module), image)
    if status:
        raise RuntimeError(f"cuModuleLoadData failed: {status}")
    status = lib.cuModuleGetFunction(C.byref(kernel), module, entry)
    if status:
        raise RuntimeError(f"cuModuleGetFunction {entry} failed: {status}")
    evidence.update(entry=entry.decode(), blocks=blocks, threads=threads)

    def run(state, *rest):
        # Module lifetime is the CUDA primary context's lifetime, including
        # graphs holding a function reference after capture. No ownership transfer.
        if len(rest) + 1 != inputs:
            raise ValueError("wrong CUDA kernel argument count")
        result = tuple(torch.empty_like(state) for _ in range(outputs))
        n = inputs + outputs
        values = (ptr * n)(*(t.data_ptr() for t in (state, *rest, *result)))
        args = (ptr * n)(*(C.addressof(values) + i * C.sizeof(ptr) for i in range(n)))
        stream = torch.cuda.current_stream(state.device).cuda_stream
        error = lib.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, None)
        if error:
            raise RuntimeError(f"cuLaunchKernel error {error}")
        return result[0] if outputs == 1 else result

    return run


def build(name, out, evidence):
    if name == "torch":
        return lambda state, scale: state * scale.view(1, 16, 1, 1)
    if name == "triton":
        from decay_triton import run

        return run
    if name == "cuda":
        return _cuda(out, evidence)
    if name == "iree":
        return _iree(out, evidence)
    raise ValueError(f"unsupported backend {name}")
