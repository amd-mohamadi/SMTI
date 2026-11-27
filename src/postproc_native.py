"""Optional C++17 post-processing accelerator (diagonal GMM + BIC selection).

Loads ``src/native/libsmti_postproc_cpu.so`` lazily on first use. Returns
``None`` if the library is not built or if ``SMTI_POSTPROC_BACKEND=sklearn``
is set, allowing :mod:`src.utilities` to fall back transparently to
``sklearn.mixture.GaussianMixture``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "native" / "libsmti_postproc_cpu.so"
_LIB: Optional[ctypes.CDLL] = None
_LOAD_ATTEMPTED = False


def _get_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LOAD_ATTEMPTED
    if os.environ.get("SMTI_POSTPROC_BACKEND", "auto").strip().lower() == "sklearn":
        return None
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    if not _LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn = lib.smti_diag_gmm_bic_f64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),  # X
            ctypes.c_int64,                   # N
            ctypes.c_int32,                   # D
            ctypes.c_int32,                   # k_max
            ctypes.c_int32,                   # n_init
            ctypes.c_int32,                   # max_iter
            ctypes.c_double,                  # tol
            ctypes.c_double,                  # reg_covar
            ctypes.c_uint64,                  # seed
            ctypes.POINTER(ctypes.c_double),  # out_bics
            ctypes.POINTER(ctypes.c_int32),   # out_best_k
            ctypes.POINTER(ctypes.c_double),  # out_resp
        ]
        fn.restype = ctypes.c_int
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def postproc_native_available() -> bool:
    return _get_lib() is not None


def diag_gmm_bic_native(
    features: np.ndarray,
    k_max: int,
    seed: int,
    n_init: int = 3,
    max_iter: int = 100,
    tol: float = 1e-3,
    reg_covar: float = 1e-4,
) -> Optional[Tuple[np.ndarray, Dict[int, float]]]:
    """Run C++17 diagonal GMM + BIC selection, or return ``None`` if unavailable."""
    lib = _get_lib()
    if lib is None:
        return None

    X = np.ascontiguousarray(features, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] <= 0 or X.shape[1] <= 0:
        return None
    if not np.all(np.isfinite(X)):
        return None

    n_samples, n_dims = int(X.shape[0]), int(X.shape[1])
    k_hi = min(max(int(k_max), 1), n_samples)

    out_bics = np.empty(k_hi, dtype=np.float64)
    out_best_k = ctypes.c_int32(1)
    out_resp = np.empty(n_samples * k_hi, dtype=np.float64)

    rc = lib.smti_diag_gmm_bic_f64(
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(n_samples),
        ctypes.c_int32(n_dims),
        ctypes.c_int32(k_hi),
        ctypes.c_int32(int(n_init)),
        ctypes.c_int32(int(max_iter)),
        ctypes.c_double(float(tol)),
        ctypes.c_double(float(reg_covar)),
        ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        out_bics.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_best_k),
        out_resp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        return None

    best_k = int(out_best_k.value)
    if best_k < 1 or best_k > k_hi:
        return None

    resp = out_resp[: n_samples * best_k].reshape(n_samples, best_k).copy()
    bic_by_k = {k + 1: float(out_bics[k]) for k in range(k_hi)}
    return resp, bic_by_k
