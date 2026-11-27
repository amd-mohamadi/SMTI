#!/usr/bin/env python3
"""Build SMTI C++17 / CUDA native shared libraries (XLA FFI + post-processing).

Run from any directory with the target Python environment::

    python SMTI/src/native/build_native.py [--cpu-only] [--cuda-arch sm_86] [--sanitizer]

Produces (next to this script):
  - ``libsmti_likelihood_cpu.so``   (g++ C++17 + OpenMP + -march=native, XLA FFI)
  - ``libsmti_likelihood_cuda.so``  (nvcc C++17, XLA FFI; built when nvcc is present)
  - ``libsmti_postproc_cpu.so``     (g++ C++17, fast diagonal GMM + Kagan medoid)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent


def _nvcc_has_cicc(nvcc_path: str) -> bool:
    p = Path(nvcc_path).resolve()
    root = p.parent.parent
    return (
        (root / "nvvm" / "bin" / "cicc").is_file()
        or (root / "targets" / "x86_64-linux" / "nvvm" / "bin" / "cicc").is_file()
    )


def _find_nvcc() -> str | None:
    candidates: list[str] = []
    if os.environ.get("NVCC"):
        candidates.append(os.environ["NVCC"])
    for c in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12/bin/nvcc"):
        if os.path.isfile(c):
            candidates.append(c)
    found = shutil.which("nvcc")
    if found:
        candidates.append(found)
    env_bin = Path(sys.executable).resolve().parent / "nvcc"
    if env_bin.is_file():
        candidates.append(str(env_bin))
    for c in candidates:
        if _nvcc_has_cicc(c):
            return c
    return candidates[0] if candidates else None


def _jax_ffi_include_dir() -> str:
    import jax

    return str(jax.ffi.include_dir())


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_cpu_ffi(include_dir: str, sanitizer: bool = False) -> Path:
    src = NATIVE_DIR / "smti_likelihood_cpu.cpp"
    out = NATIVE_DIR / "libsmti_likelihood_cpu.so"
    cxx = os.environ.get("CXX", "g++")
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fopenmp",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        "-isystem",
        str(include_dir),
        f"-I{NATIVE_DIR}",
    ]
    if sanitizer:
        cmd.extend(["-fsanitize=address,undefined", "-g"])
    else:
        cmd.append("-march=native")
    cmd.extend([str(src), "-o", str(out), "-lm"])
    _run(cmd)
    return out


def build_cuda_ffi(include_dir: str, cuda_arch: str | None = None) -> Path | None:
    nvcc = _find_nvcc()
    if nvcc is None:
        print("Skipping CUDA FFI build: nvcc not found.", flush=True)
        return None
    src = NATIVE_DIR / "smti_likelihood_cuda.cu"
    out = NATIVE_DIR / "libsmti_likelihood_cuda.so"
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC,-Wall,-Wextra,-Wno-unused-parameter",
        "-isystem",
        str(include_dir),
        f"-I{NATIVE_DIR}",
    ]
    if cuda_arch:
        cmd.append(f"-arch={cuda_arch}")
    else:
        # Cover Ampere A100 (sm_80), A40 / RTX A2000 (sm_86), Ada (sm_89), Hopper (sm_90) + PTX fallback
        for sm in ("80", "86", "89", "90"):
            cmd.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
        cmd.extend(["-gencode", "arch=compute_86,code=compute_86"])
    cmd.extend([str(src), "-o", str(out)])
    _run(cmd)
    return out


def build_postproc_cpu(sanitizer: bool = False) -> Path | None:
    src = NATIVE_DIR / "smti_postproc_cpu.cpp"
    if not src.exists():
        print("Skipping postproc CPU build: smti_postproc_cpu.cpp not found.", flush=True)
        return None
    out = NATIVE_DIR / "libsmti_postproc_cpu.so"
    cxx = os.environ.get("CXX", "g++")
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{NATIVE_DIR}",
    ]
    if sanitizer:
        cmd.extend(["-fsanitize=address,undefined", "-g"])
    else:
        cmd.append("-march=native")
    cmd.extend([str(src), "-o", str(out), "-lm"])
    _run(cmd)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SMTI C++17 / CUDA native libraries.")
    parser.add_argument("--cpu-only", action="store_true", help="Skip CUDA build even if nvcc is present.")
    parser.add_argument("--cuda-arch", type=str, default=None, help="Specific nvcc -arch (e.g. sm_86).")
    parser.add_argument("--sanitizer", action="store_true", help="Build CPU libs with ASan/UBSan.")
    args = parser.parse_args()

    inc = _jax_ffi_include_dir()
    print(f"JAX FFI include dir: {inc}", flush=True)
    build_cpu_ffi(inc, sanitizer=args.sanitizer)
    if not args.cpu_only:
        build_cuda_ffi(inc, cuda_arch=args.cuda_arch)
    build_postproc_cpu(sanitizer=args.sanitizer)
    print("Native build complete.", flush=True)


if __name__ == "__main__":
    main()
