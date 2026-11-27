"""Parity and regression tests for C++17/CUDA XLA FFI likelihood,
vectorized Tape_MT6, native C++ diagonal GMM+BIC, and fast loader/medoid paths.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
try:
    import pytest
except ImportError:  # pragma: no cover - standalone runner without pytest
    class _DummyPytest:
        class mark:
            @staticmethod
            def parametrize(*_a, **_kw):
                return lambda fn: fn
        @staticmethod
        def skip(msg):
            print(f"SKIP: {msg}")
            return None
    pytest = _DummyPytest()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp

from src.ffi_likelihood import ffi_available, ffi_loglikelihood
from src.inversion_blackjax import InversionBlackJAX
from src.inversion_blackjax_batched import (
    _make_model,
    clear_program_cache,
    run_batched,
)
from src.postproc_native import diag_gmm_bic_native, postproc_native_available
from src.tape import MT33_MT6, Tape_MT33, Tape_MT6
from src.utilities import (
    _diag_gmm_bic,
    cluster_orientation_params,
    generate_synthetic_event_data,
    kagan_angles_deg,
)


def _make_batch_data(
    B: int,
    N_pol: int,
    N_ar: int,
    N_loc: int,
    dtype,
    seed: int = 0,
    inc_prob: float = 0.0,
    poison_masked: bool = False,
):
    rng = np.random.default_rng(seed)
    a_pol = rng.standard_normal((B, N_pol, N_loc, 6)) * 0.6
    pol_mask = np.zeros((B, N_pol))
    n_pol_actual = np.zeros(B, dtype=np.int32)
    error_pol = rng.uniform(0.02, 0.3, size=(B, N_pol))
    incorrect_prob = np.full((B, N_pol), inc_prob)

    a1_ar = rng.standard_normal((B, N_ar, N_loc, 6)) * 0.6
    a2_ar = rng.standard_normal((B, N_ar, N_loc, 6)) * 0.6
    ar_mask = np.zeros((B, N_ar))
    n_ar_actual = np.zeros(B, dtype=np.int32)
    amp_ratio_obs = np.exp(rng.standard_normal((B, N_ar)) * 0.7)
    log_ratio_sigma = rng.uniform(0.05, 0.5, size=(B, N_ar))

    for b in range(B):
        np_b = max(1, N_pol - (b % max(1, N_pol // 2))) if N_pol > 0 else 0
        na_b = max(1, N_ar - (b % max(1, N_ar // 2))) if N_ar > 0 else 0
        n_pol_actual[b] = np_b
        n_ar_actual[b] = na_b
        pol_mask[b, :np_b] = 1.0
        ar_mask[b, :na_b] = 1.0
        if poison_masked:
            if np_b < N_pol:
                a_pol[b, np_b:] = np.nan
                error_pol[b, np_b:] = 0.0
            if na_b < N_ar:
                a1_ar[b, na_b:] = np.nan
                a2_ar[b, na_b:] = np.inf
                amp_ratio_obs[b, na_b:] = -5.0
                log_ratio_sigma[b, na_b:] = 0.0

    return {
        "a_pol": jnp.asarray(a_pol, dtype=dtype),
        "pol_mask": jnp.asarray(pol_mask, dtype=dtype),
        "error_pol": jnp.asarray(error_pol, dtype=dtype),
        "incorrect_prob": jnp.asarray(incorrect_prob, dtype=dtype),
        "a1_ar": jnp.asarray(a1_ar, dtype=dtype),
        "a2_ar": jnp.asarray(a2_ar, dtype=dtype),
        "ar_mask": jnp.asarray(ar_mask, dtype=dtype),
        "amp_ratio_obs": jnp.asarray(amp_ratio_obs, dtype=dtype),
        "log_ratio_sigma": jnp.asarray(log_ratio_sigma, dtype=dtype),
        "n_pol_actual": jnp.asarray(n_pol_actual, dtype=jnp.int32),
        "n_ar_actual": jnp.asarray(n_ar_actual, dtype=jnp.int32),
    }


def _make_positions(B: int, P: int, dtype, seed: int = 123):
    rng = np.random.default_rng(seed)
    return {
        "gamma": jnp.asarray(rng.standard_normal((B, P)), dtype=dtype),
        "delta": jnp.asarray(rng.standard_normal((B, P)), dtype=dtype),
        "kappa": jnp.asarray(rng.standard_normal((B, P)), dtype=dtype),
        "h": jnp.asarray(rng.standard_normal((B, P)), dtype=dtype),
        "sigma": jnp.asarray(rng.standard_normal((B, P)), dtype=dtype),
        "sigma_amp_ratio": jnp.asarray(rng.standard_normal((B, P)) * 0.5, dtype=dtype),
    }


def test_vectorized_tape_mt6_parity():
    rng = np.random.default_rng(7)
    n = 2000
    g = rng.uniform(-np.pi / 6.0, np.pi / 6.0, n)
    d = rng.uniform(-np.pi / 2.0, np.pi / 2.0, n)
    k = rng.uniform(0.0, 2.0 * np.pi, n)
    h = rng.uniform(0.0, 1.0, n)
    s = rng.uniform(-np.pi / 2.0, np.pi / 2.0, n)
    # Include exact boundary/pole cases
    d[0], d[1], h[2], h[3] = np.pi / 2.0, -np.pi / 2.0, 0.0, 1.0

    got = Tape_MT6(g, d, k, h, s)
    expected = np.column_stack(
        [MT33_MT6(Tape_MT33(g[i], d[i], k[i], h[i], s[i])) for i in range(n)]
    )
    assert got.shape == (6, n)
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("has_pol,has_ar", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("inc_prob", [0.0, 0.08])
def test_ffi_vs_jax_fp64_parity(has_pol, has_ar, inc_prob):
    if not ffi_available():
        pytest.skip("Native XLA FFI library not built for active backend")
    if not jax.config.jax_enable_x64:
        pytest.skip("x64 disabled in this process")

    B, P, N_pol, N_ar, N_loc = 6, 64, 24, 32, 25
    data_b = _make_batch_data(B, N_pol, N_ar, N_loc, jnp.float64, inc_prob=inc_prob)
    pos_b = _make_positions(B, P, jnp.float64)

    @jax.jit
    def eval_pair(d_b, p_b):
        def one(d, p):
            _, ll_jax = _make_model(d, has_pol, has_ar, (3.0, 3.0), (3.0, 3.0), 2.0, use_ffi=False)
            _, ll_ffi = _make_model(d, has_pol, has_ar, (3.0, 3.0), (3.0, 3.0), 2.0, use_ffi=True)
            return jax.vmap(ll_jax)(p), jax.vmap(ll_ffi)(p)
        return jax.vmap(one)(d_b, p_b)

    ref, got = eval_pair(data_b, pos_b)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-11)


def test_ffi_masked_nan_isolation_and_early_exit():
    if not ffi_available():
        pytest.skip("Native XLA FFI library not built for active backend")

    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    B, P, N_pol, N_ar, N_loc = 4, 32, 16, 16, 15
    clean = _make_batch_data(B, N_pol, N_ar, N_loc, dt, poison_masked=False)
    poison = _make_batch_data(B, N_pol, N_ar, N_loc, dt, poison_masked=True)
    pos_b = _make_positions(B, P, dt)
    active_b = jnp.asarray([1, 0, 1, 0], dtype=jnp.int32)

    @jax.jit
    def eval_ffi(d_b, p_b, act_b):
        def one(d, p, a):
            _, ll_ffi = _make_model(d, True, True, (3.0, 3.0), (3.0, 3.0), 2.0, use_ffi=True, active=a)
            return jax.vmap(ll_ffi)(p)
        return jax.vmap(one)(d_b, p_b, act_b)

    out_clean = np.asarray(eval_ffi(clean, pos_b, active_b))
    out_poison = np.asarray(eval_ffi(poison, pos_b, active_b))

    # Poisoned masked rows must produce EXACT 0.0 difference on active rows.
    np.testing.assert_array_equal(out_clean[0], out_poison[0])
    np.testing.assert_array_equal(out_clean[2], out_poison[2])
    # Inactive entries must early-exit with exact 0.0.
    np.testing.assert_array_equal(out_clean[1], np.zeros(P))
    np.testing.assert_array_equal(out_clean[3], np.zeros(P))


def test_ffi_fp32_parity():
    if not ffi_available():
        pytest.skip("Native XLA FFI library not built for active backend")

    B, P, N_pol, N_ar, N_loc = 4, 128, 32, 48, 25
    data_b = _make_batch_data(B, N_pol, N_ar, N_loc, jnp.float32)
    pos_b = _make_positions(B, P, jnp.float32)

    @jax.jit
    def eval_pair(d_b, p_b):
        def one(d, p):
            _, ll_jax = _make_model(d, True, True, (3.0, 3.0), (3.0, 3.0), 2.0, use_ffi=False)
            _, ll_ffi = _make_model(d, True, True, (3.0, 3.0), (3.0, 3.0), 2.0, use_ffi=True)
            return jax.vmap(ll_jax)(p), jax.vmap(ll_ffi)(p)
        return jax.vmap(one)(d_b, p_b)

    with jax.default_matmul_precision("highest"):
        ref, got = eval_pair(data_b, pos_b)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=2e-5, atol=2e-4)


def test_ffi_unbatched_and_batched_smc_parity_fp64():
    if not ffi_available():
        pytest.skip("Native XLA FFI library not built for active backend")
    if not jax.config.jax_enable_x64:
        pytest.skip("x64 disabled in this process")

    rng = np.random.default_rng(42)
    az = rng.uniform(0, 360, 14)
    to = rng.uniform(15, 85, 14)
    true_mt6 = Tape_MT6(0.0, 0.0, np.radians(40.0), np.cos(np.radians(60.0)), np.radians(-20.0))
    ev = generate_synthetic_event_data(
        ["PPolarity", "P/SHAmplitudeRatio", "P/SVAmplitudeRatio"],
        true_mt6,
        az,
        to,
        uid="syn_ffi_parity",
        rng=rng,
    )

    inv = InversionBlackJAX(
        ev,
        inversion_options=["PPolarity", "P/SHAmplitudeRatio", "P/SVAmplitudeRatio"],
        num_particles=128,
        num_chains=2,
        mcmc_kernel="mwg_irmh",
        num_mcmc_steps=4,
        max_smc_iterations=25,
        location_samples_n=5,
        azimuth_error=5.0,
        takeoff_error=8.0,
        random_seed=101,
    )

    clear_program_cache()
    res_jax = run_batched(inv, [("ev0", ev)], smc_dtype="float64", likelihood_backend="jax")["ev0"]
    res_ffi = run_batched(inv, [("ev0", ev)], smc_dtype="float64", likelihood_backend="ffi")["ev0"]

    for field in ("gamma", "delta", "kappa", "h", "sigma", "ln_p"):
        np.testing.assert_allclose(
            getattr(res_ffi, field),
            getattr(res_jax, field),
            rtol=1e-10,
            atol=1e-10,
        )


def test_native_diag_gmm_bic_parity():
    if not postproc_native_available():
        pytest.skip("Native post-processing library not built")

    rng = np.random.default_rng(99)
    # Clear 2-mode 4D dataset
    c1 = rng.normal(loc=[-2.0, 0.0, 1.0, -0.5], scale=0.25, size=(1500, 4))
    c2 = rng.normal(loc=[2.0, 1.5, -1.0, 0.5], scale=0.25, size=(1500, 4))
    X = np.vstack([c1, c2])

    resp_nat, bics_nat = diag_gmm_bic_native(X, k_max=5, seed=0)
    assert resp_nat.shape[0] == X.shape[0]
    np.testing.assert_allclose(resp_nat.sum(axis=1), 1.0, atol=1e-12)
    best_k_nat = min(bics_nat, key=bics_nat.get)
    assert best_k_nat == 2

    # Compare against sklearn directly
    old_env = os.environ.get("SMTI_POSTPROC_BACKEND")
    try:
        os.environ["SMTI_POSTPROC_BACKEND"] = "sklearn"
        resp_sk, bics_sk = _diag_gmm_bic(X, k_max=5, seed=0)
    finally:
        if old_env is None:
            os.environ.pop("SMTI_POSTPROC_BACKEND", None)
        else:
            os.environ["SMTI_POSTPROC_BACKEND"] = old_env

    assert min(bics_sk, key=bics_sk.get) == 2
    # BIC for K=1 and K=2 should match sklearn very closely
    np.testing.assert_allclose(bics_nat[1], bics_sk[1], rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(bics_nat[2], bics_sk[2], rtol=1e-3, atol=20.0)


def test_vectorized_member_medoid_parity():
    rng = np.random.default_rng(11)
    n = 600
    k = rng.uniform(0.0, 2.0 * np.pi, n)
    h = rng.uniform(0.1, 0.95, n)
    s = rng.uniform(-np.pi / 2.0, np.pi / 2.0, n)
    out = cluster_orientation_params(k, h, s, k_max=3, seed=0, mode_representative="medoid")
    assert out["n_modes_dc"] >= 1
    assert np.isfinite(out["dc_mode0_strike_deg"])
    assert np.isfinite(out["dc_q90_within_mode_deg"])


if __name__ == "__main__":
    print("Running test_ffi_likelihood.py on backend:", jax.default_backend(), "x64:", jax.config.jax_enable_x64)
    test_vectorized_tape_mt6_parity()
    print("  [PASS] vectorized Tape_MT6 parity")
    if jax.config.jax_enable_x64:
        for hp, ha in [(True, True), (True, False), (False, True)]:
            for inc in [0.0, 0.08]:
                test_ffi_vs_jax_fp64_parity(hp, ha, inc)
        print("  [PASS] FFI vs JAX fp64 parity (all pol/ar/inc_prob modes)")
    test_ffi_masked_nan_isolation_and_early_exit()
    print("  [PASS] FFI masked NaN isolation & early exit")
    test_ffi_fp32_parity()
    print("  [PASS] FFI vs JAX fp32 parity")
    if jax.config.jax_enable_x64:
        test_ffi_unbatched_and_batched_smc_parity_fp64()
        print("  [PASS] FFI vs JAX end-to-end batched SMC fp64 parity")
    test_native_diag_gmm_bic_parity()
    print("  [PASS] Native C++17 diag GMM+BIC parity")
    test_vectorized_member_medoid_parity()
    print("  [PASS] Vectorized Kagan medoid")
    print("ALL PASS")
