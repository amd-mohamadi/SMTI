"""JAX XLA FFI wrapper for the fused C++17 (CPU) and CUDA C++ (GPU) SMTI likelihood.

Loads ``src/native/libsmti_likelihood_cpu.so`` and/or
``src/native/libsmti_likelihood_cuda.so`` lazily on first use and registers
them under the XLA FFI target name ``"smti_loglik"`` for ``platform="cpu"``
and ``platform="CUDA"`` respectively.

When the compiled library for the active JAX backend is missing, callers can
check :func:`ffi_available` and fall back transparently to the pure-JAX
implementation.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_TARGET_NAME = "smti_loglik"

_LOADED_LIBS: dict[str, ctypes.CDLL] = {}
_REGISTERED_PLATFORMS: set[str] = set()
_FAILED_PLATFORMS: set[str] = set()


def _normalize_platform(platform: Optional[str]) -> str:
    if platform is None:
        try:
            p = jax.default_backend().lower()
        except Exception:
            p = "cpu"
    else:
        p = str(platform).lower()
    if p in ("gpu", "cuda"):
        return "CUDA"
    return "cpu"


def _ensure_registered(platform: Optional[str] = None) -> bool:
    """Load and register the FFI target for ``platform`` if available."""
    plat = _normalize_platform(platform)
    if plat in _REGISTERED_PLATFORMS:
        return True
    if plat in _FAILED_PLATFORMS:
        return False

    if plat == "CUDA":
        lib_path = _NATIVE_DIR / "libsmti_likelihood_cuda.so"
        sym_name = "smti_loglik_cuda"
    else:
        lib_path = _NATIVE_DIR / "libsmti_likelihood_cpu.so"
        sym_name = "smti_loglik_cpu"

    if not lib_path.is_file():
        _FAILED_PLATFORMS.add(plat)
        return False

    try:
        lib = ctypes.CDLL(str(lib_path))
        sym = getattr(lib, sym_name)
        jax.ffi.register_ffi_target(
            _TARGET_NAME,
            jax.ffi.pycapsule(sym),
            platform=plat,
        )
        _LOADED_LIBS[plat] = lib
        _REGISTERED_PLATFORMS.add(plat)
        return True
    except Exception:
        _FAILED_PLATFORMS.add(plat)
        return False


def ffi_available(platform: Optional[str] = None) -> bool:
    """Return True if the compiled XLA FFI kernel is loaded for ``platform``."""
    return _ensure_registered(platform)


def ensure_all_ffi_registered() -> dict[str, bool]:
    """Attempt to register both CPU and CUDA targets (best-effort)."""
    return {
        "cpu": _ensure_registered("cpu"),
        "CUDA": _ensure_registered("CUDA"),
    }


def ffi_loglikelihood(
    mt6: jax.Array,
    sigma_ar: jax.Array,
    *,
    a_pol: Optional[jax.Array],
    pol_mask: Optional[jax.Array],
    error_pol: Optional[jax.Array],
    incorrect_prob: Optional[jax.Array],
    a1_ar: Optional[jax.Array],
    a2_ar: Optional[jax.Array],
    ar_mask: Optional[jax.Array],
    amp_ratio_obs: Optional[jax.Array],
    log_ratio_sigma: Optional[jax.Array],
    n_pol_actual: jax.Array,
    n_ar_actual: jax.Array,
    active: jax.Array,
    has_pol: bool,
    has_ar: bool,
) -> jax.Array:
    """Evaluate the fused SMTI log-likelihood via XLA FFI.

    Designed to be called for a SINGLE particle inside ``loglikelihood_fn``
    (``mt6`` shape ``(6,)``, ``sigma_ar`` scalar ``()``) and transformed by
    arbitrary ``jax.vmap`` wrappers (over ``P`` particles and/or ``B`` batch
    entries) using ``vmap_method="expand_dims"`` without replicating the
    station matrices across particles.
    """
    ensure_all_ffi_registered()

    dt = mt6.dtype
    if not has_pol:
        a_pol = jnp.zeros((1, 1, 6), dtype=dt)
        pol_mask = jnp.zeros((1,), dtype=dt)
        error_pol = jnp.ones((1,), dtype=dt)
        incorrect_prob = jnp.zeros((1,), dtype=dt)
        n_pol_actual = jnp.asarray(0, dtype=jnp.int32)
    if not has_ar:
        sigma_ar = jnp.asarray(1.0, dtype=dt)
        a1_ar = jnp.zeros((1, 1, 6), dtype=dt)
        a2_ar = jnp.zeros((1, 1, 6), dtype=dt)
        ar_mask = jnp.zeros((1,), dtype=dt)
        amp_ratio_obs = jnp.ones((1,), dtype=dt)
        log_ratio_sigma = jnp.ones((1,), dtype=dt)
        n_ar_actual = jnp.asarray(0, dtype=jnp.int32)

    out_type = jax.ShapeDtypeStruct(mt6.shape[:-1], dt)
    call = jax.ffi.ffi_call(
        _TARGET_NAME,
        out_type,
        vmap_method="expand_dims",
    )
    return call(
        mt6,
        jnp.asarray(sigma_ar, dtype=dt),
        jnp.asarray(a_pol, dtype=dt),
        jnp.asarray(pol_mask, dtype=dt),
        jnp.asarray(error_pol, dtype=dt),
        jnp.asarray(incorrect_prob, dtype=dt),
        jnp.asarray(a1_ar, dtype=dt),
        jnp.asarray(a2_ar, dtype=dt),
        jnp.asarray(ar_mask, dtype=dt),
        jnp.asarray(amp_ratio_obs, dtype=dt),
        jnp.asarray(log_ratio_sigma, dtype=dt),
        jnp.asarray(n_pol_actual, dtype=jnp.int32),
        jnp.asarray(n_ar_actual, dtype=jnp.int32),
        jnp.asarray(active, dtype=jnp.int32),
    )
