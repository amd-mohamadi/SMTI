"""Unit tests for zenith (>180 deg) and nadir (<0 deg) pole folding in
SMTI/src/data_prep.py:build_location_samples_from_errors.

Verifies:
1. Zenith (>180 deg) and nadir (<0 deg) pole crossings fold takeoff into [0, 180]
   AND flip azimuth by +180 deg (mod 360).
2. Exact 3D ray unit vector continuity across both poles and multi-wrap angles
   (to == 0, 180, -10, 190, -190, 370, -370 deg).
3. Exact forward_model.station_angles continuity for P, SH, and SV across poles
   (A_P exact equality; |A_SH @ M| and |A_SV @ M| continuous; exact sign flip of
   local spherical basis vectors phi_hat and theta_hat on flipped rays).
4. Non-flipped rays (0 <= to <= 180) remain bit-identical to simple mod-360.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SMTI_ROOT = Path(__file__).resolve().parents[1]
if str(SMTI_ROOT) not in sys.path:
    sys.path.insert(0, str(SMTI_ROOT))

from src.data_prep import build_location_samples_from_errors  # noqa: E402
from src.forward_model import forward_amplitude, station_angles  # noqa: E402


def _make_event(az_deg: np.ndarray, to_deg: np.ndarray) -> dict:
    n = len(az_deg)
    return {
        "UID": "test_pole_event",
        "PPolarity": {
            "Stations": {
                "Name": [f"ST{i:02d}" for i in range(n)],
                "Azimuth": np.asarray(az_deg, dtype=float),
                "TakeOffAngle": np.asarray(to_deg, dtype=float),
            },
            "Measured": np.ones((n, 1)),
            "Error": np.full((n, 1), 0.1),
        },
    }


def _ray_vec_ned(az_deg: np.ndarray, to_deg: np.ndarray) -> np.ndarray:
    az = np.deg2rad(az_deg)
    to = np.deg2rad(to_deg)
    return np.column_stack([
        np.sin(to) * np.cos(az),  # North (x)
        np.sin(to) * np.sin(az),  # East (y)
        np.cos(to),               # Down (z)
    ])


class _FixedDrawRNG:
    """Deterministic stub RNG that returns pre-specified (az, to) draws."""

    def __init__(self, az_draws: np.ndarray, to_draws: np.ndarray):
        self._az = [np.asarray(a, dtype=float) for a in az_draws]
        self._to = [np.asarray(t, dtype=float) for t in to_draws]
        self._call = 0

    def normal(self, loc, scale):
        idx = self._call // 2
        is_to = (self._call % 2) == 1
        self._call += 1
        return self._to[idx].copy() if is_to else self._az[idx].copy()


def test_zenith_and_nadir_pole_folding_exact():
    """Verify exact (to, az) folding at zenith (>180) and nadir (<0) poles."""
    az0 = np.array([35.0, 210.0, 350.0, 0.0])
    to0 = np.array([175.0, 5.0, 170.0, 10.0])
    ev = _make_event(az0, to0)

    # Controlled raw draws spanning zenith, nadir, exact poles, and multi-wrap
    raw_az = np.array([
        [35.0, 210.0, 350.0, 0.0],
        [45.0, 225.0, 10.0, 355.0],
        [12.5, 192.5, 270.0, 90.0],
    ])
    raw_to = np.array([
        [190.0, -10.0, 180.0, 0.0],       # zenith cross, nadir cross, exact 180, exact 0
        [170.0, 15.0, 370.0, -190.0],     # non-flipped, non-flipped, +370 (no flip), -190 (no flip)
        [355.0, -370.0, 550.0, -175.0],   # 355 (flip), -370 -> 350 (flip), 550 -> 190 (flip), -175 -> 185 (flip)
    ])

    samples = build_location_samples_from_errors(
        ev,
        rng=_FixedDrawRNG(raw_az, raw_to),
        n_samples=len(raw_to),
        azimuth_error=1.0,
        takeoff_error=1.0,
    )
    assert samples is not None and len(samples) == 3

    expected_to = np.array([
        [170.0, 10.0, 180.0, 0.0],
        [170.0, 15.0, 10.0, 170.0],
        [5.0, 10.0, 170.0, 175.0],
    ])
    expected_az = np.array([
        [215.0, 30.0, 350.0, 0.0],
        [45.0, 225.0, 10.0, 355.0],
        [192.5, 12.5, 90.0, 270.0],
    ])

    for k, s in enumerate(samples):
        got_az = s["Azimuth"].ravel()
        got_to = s["TakeOffAngle"].ravel()
        assert np.all((got_to >= 0.0) & (got_to <= 180.0))
        assert np.all((got_az >= 0.0) & (got_az < 360.0))
        np.testing.assert_allclose(got_to, expected_to[k], atol=1e-12)
        np.testing.assert_allclose(got_az, expected_az[k], atol=1e-12)
        # Exact 3D ray unit vector equivalence between raw and folded angles
        np.testing.assert_allclose(
            _ray_vec_ned(got_az, got_to),
            _ray_vec_ned(raw_az[k], raw_to[k]),
            atol=1e-14,
        )


def test_forward_model_station_angles_continuity_across_poles():
    """Verify P, SH, and SV radiation coefficients and amplitudes stay smooth
    and exact when crossing both zenith (180 deg) and nadir (0 deg) poles."""
    az0 = np.array([37.0, 142.0, 265.0, 318.0])
    ev = _make_event(az0, np.array([175.0, 175.0, 5.0, 5.0]))

    raw_az = np.vstack([az0, az0, az0, az0])
    raw_to = np.array([
        [179.9, 179.9, 0.1, 0.1],     # just before poles
        [180.1, 180.1, -0.1, -0.1],   # just past poles (flipped)
        [195.0, 205.0, -15.0, -25.0], # well past poles (flipped)
        [165.0, 155.0, 15.0, 25.0],   # well before poles (unflipped)
    ])

    samples = build_location_samples_from_errors(
        ev,
        rng=_FixedDrawRNG(raw_az, raw_to),
        n_samples=len(raw_to),
        azimuth_error=1.0,
        takeoff_error=1.0,
    )

    mt = np.array([-0.42, 0.18, 0.31, -0.55, -0.49, 0.27], dtype=float)

    for k, s in enumerate(samples):
        got_az = s["Azimuth"].ravel()
        got_to = s["TakeOffAngle"].ravel()
        flipped = np.mod(raw_to[k], 360.0) > 180.0
        sign = np.where(flipped, -1.0, 1.0)[:, None]

        # P radiation vector is strictly identical (depends only on r_i * r_j)
        ap_raw = station_angles((raw_az[k], raw_to[k]), "p")
        ap_got = station_angles((got_az, got_to), "p")
        np.testing.assert_allclose(ap_got, ap_raw, atol=1e-14)

        # SH and SV unit basis vectors flip sign across poles; magnitudes match exactly
        for ph in ("sh", "sv"):
            a_raw = station_angles((raw_az[k], raw_to[k]), ph)
            a_got = station_angles((got_az, got_to), ph)
            np.testing.assert_allclose(a_got, sign * a_raw, atol=1e-14)
            amp_raw = np.abs(forward_amplitude(mt, (raw_az[k], raw_to[k]), ph))
            amp_got = np.abs(forward_amplitude(mt, (got_az, got_to), ph))
            np.testing.assert_allclose(amp_got, amp_raw, atol=1e-14)

    # Check smooth continuity across the pole between step 0 (179.9 / 0.1) and step 1 (180.1 / -0.1)
    p0 = forward_amplitude(mt, samples[0], "p")
    p1 = forward_amplitude(mt, samples[1], "p")
    sh0 = np.abs(forward_amplitude(mt, samples[0], "sh"))
    sh1 = np.abs(forward_amplitude(mt, samples[1], "sh"))
    sv0 = np.abs(forward_amplitude(mt, samples[0], "sv"))
    sv1 = np.abs(forward_amplitude(mt, samples[1], "sv"))
    # A 0.2 deg step across the pole changes amplitudes by < 5e-3 (vs O(1) discontinuity if unflipped!)
    assert np.max(np.abs(p1 - p0)) < 5e-3
    assert np.max(np.abs(sh1 - sh0)) < 5e-3
    assert np.max(np.abs(sv1 - sv0)) < 5e-3


def test_non_flipped_rays_bit_identical_and_gaussian_pole_crossings():
    """Non-flipped rays remain bit-identical; Gaussian draws crossing poles
    produce exact ray-vector continuity."""
    # 1. Strictly interior rays (0 < to < 180): bit-identical to mod 360
    az0 = np.array([15.0, 95.0, 185.0, 355.0])
    to0 = np.array([90.0, 90.0, 90.0, 90.0])
    ev = _make_event(az0, to0)

    rng_a = np.random.default_rng(12345)
    samples = build_location_samples_from_errors(
        ev, rng=rng_a, n_samples=200, azimuth_error=10.0, takeoff_error=5.0
    )
    rng_b = np.random.default_rng(12345)
    for s in samples:
        az_raw = rng_b.normal(az0, 10.0)
        to_raw = rng_b.normal(to0, 5.0)
        assert np.all((to_raw >= 0.0) & (to_raw <= 180.0))
        np.testing.assert_array_equal(s["Azimuth"].ravel(), np.mod(az_raw, 360.0))
        np.testing.assert_array_equal(s["TakeOffAngle"].ravel(), np.mod(to_raw, 360.0))

    # 2. Near-pole Gaussian draws with azimuth_error=0: verify both flipped and non-flipped
    ev_poles = _make_event(np.array([20.0, 240.0]), np.array([175.0, 5.0]))
    rng_c = np.random.default_rng(999)
    s_poles = build_location_samples_from_errors(
        ev_poles, rng=rng_c, n_samples=500, azimuth_error=0.0, takeoff_error=20.0
    )
    rng_d = np.random.default_rng(999)
    n_zenith_flipped = 0
    n_nadir_flipped = 0
    for s in s_poles:
        az_raw = rng_d.normal(np.array([20.0, 240.0]), 0.0)
        to_raw = rng_d.normal(np.array([175.0, 5.0]), 20.0)
        got_az = s["Azimuth"].ravel()
        got_to = s["TakeOffAngle"].ravel()
        np.testing.assert_allclose(
            _ray_vec_ned(got_az, got_to),
            _ray_vec_ned(az_raw, to_raw),
            atol=1e-14,
        )
        if to_raw[0] > 180.0:
            n_zenith_flipped += 1
            np.testing.assert_allclose(got_az[0], 200.0, atol=1e-12)
        else:
            np.testing.assert_array_equal(got_az[0], 20.0)
        if to_raw[1] < 0.0:
            n_nadir_flipped += 1
            np.testing.assert_allclose(got_az[1], 60.0, atol=1e-12)
        else:
            np.testing.assert_array_equal(got_az[1], 240.0)

    assert n_zenith_flipped > 100
    assert n_nadir_flipped > 100


if __name__ == "__main__":
    test_zenith_and_nadir_pole_folding_exact()
    test_forward_model_station_angles_continuity_across_poles()
    test_non_flipped_rays_bit_identical_and_gaussian_pole_crossings()
    print("ALL PASS (3/3)")
