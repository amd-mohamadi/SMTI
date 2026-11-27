"""Unit tests for backwards-compatible phase-specific P vs. S ray-angle support
in SMTI/src/data_prep.py.

Verifies:
1. Bit-identical backwards compatibility when Azimuth_S / TakeOffAngle_S are absent
   (both unperturbed and perturbed with build_location_samples_from_errors), AND
   bit-identical P-phase draws when Azimuth_S / TakeOffAngle_S are present.
2. Exact phase-specific dispatch in amplitude_ratio_matrix (P/SH, P/SV, SH/SV),
   polarity_matrix (PPolarity, SHPolarity, SVPolarity), and amplitude_matrix
   (PAmplitude, SHAmplitude, SVAmplitude) — both unperturbed and perturbed.
3. Cross-key S-angle capture and station-subset index alignment (e.g. PPolarity
   lacking _S while amplitude ratios provide _S on a subset of stations).
4. Shared per-station (d_az, d_to) perturbations preserve 3D differential
   refraction (to_S - to_P, az_S - az_P) on non-flipped draws and fold both P
   and S smoothly across zenith (180 deg) and nadir (0 deg) poles, including
   asymmetric crossings where only one phase crosses a pole.
5. Graceful fallback to P angles for missing or NaN per-station S entries.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

SMTI_ROOT = Path(__file__).resolve().parents[1]
if str(SMTI_ROOT) not in sys.path:
    sys.path.insert(0, str(SMTI_ROOT))

from src.data_prep import (  # noqa: E402
    _fold_spherical_angles,
    amplitude_matrix,
    amplitude_ratio_matrix,
    build_location_samples_from_errors,
    location_sample_rng,
    polarity_matrix,
)
from src.forward_model import station_angles  # noqa: E402


def _ray_vec_ned(az_deg: np.ndarray, to_deg: np.ndarray) -> np.ndarray:
    az = np.deg2rad(az_deg)
    to = np.deg2rad(to_deg)
    return np.column_stack([
        np.sin(to) * np.cos(az),  # North
        np.sin(to) * np.sin(az),  # East
        np.cos(to),               # Down
    ])


def _wrap_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed angular difference (a - b) wrapped to [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


class _FixedDrawRNG:
    """Deterministic stub RNG returning pre-specified (az, to) raw draws."""

    def __init__(self, az_draws: np.ndarray, to_draws: np.ndarray):
        self._az = [np.asarray(a, dtype=float) for a in az_draws]
        self._to = [np.asarray(t, dtype=float) for t in to_draws]
        self._call = 0

    def normal(self, loc, scale):
        idx = self._call // 2
        is_to = (self._call % 2) == 1
        self._call += 1
        return self._to[idx].copy() if is_to else self._az[idx].copy()


def _make_1d_event() -> dict:
    names = ["ST02", "ST00", "ST03", "ST01"]
    az = np.array([35.0, 140.0, 255.0, 320.0])
    to = np.array([150.0, 115.0, 75.0, 162.0])
    stations = {
        "Name": list(names),
        "Azimuth": az.copy(),
        "TakeOffAngle": to.copy(),
    }
    return {
        "UID": "test_1d_compat",
        "PPolarity": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[1.0], [-1.0], [1.0], [-1.0]]),
            "Error": np.full((4, 1), 0.05),
        },
        "SHPolarity": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[-1.0], [1.0], [-1.0], [1.0]]),
            "Error": np.full((4, 1), 0.1),
        },
        "PAmplitude": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[1.2], [0.8], [1.5], [0.9]]),
            "Error": np.full((4, 1), 0.1),
        },
        "SHAmplitude": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[2.1], [1.4], [0.7], [1.8]]),
            "Error": np.full((4, 1), 0.15),
        },
        "P/SHAmplitudeRatio": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[1.2, 2.1], [0.8, 1.4], [1.5, 0.7], [0.9, 1.8]]),
            "Error": np.full((4, 2), 0.12),
        },
        "P/SVAmplitudeRatio": {
            "Stations": copy.deepcopy(stations),
            "Measured": np.array([[1.2, 1.3], [0.8, 0.7], [1.5, 2.3], [0.9, 0.7]]),
            "Error": np.full((4, 2), 0.12),
        },
    }


def test_backwards_compat_no_s_angles_bit_identical():
    """Events without Azimuth_S/TakeOffAngle_S produce bit-identical 1D results,
    and adding _S leaves P-phase samples and PPolarity bit-identical."""
    ev_1d = _make_1d_event()

    # 1. Perturbed sample generation without _S: no _S keys & bit-identical to direct draw
    rng_a = location_sample_rng(42, ev_1d["UID"])
    samples_1d = build_location_samples_from_errors(
        ev_1d, rng=rng_a, n_samples=16, azimuth_error=6.0, takeoff_error=6.0
    )
    assert samples_1d is not None and len(samples_1d) == 16

    # Replicate exact legacy RNG draws on sorted station order
    rng_ref = location_sample_rng(42, ev_1d["UID"])
    order = np.argsort(ev_1d["PPolarity"]["Stations"]["Name"])
    az_mu = ev_1d["PPolarity"]["Stations"]["Azimuth"][order]
    to_mu = ev_1d["PPolarity"]["Stations"]["TakeOffAngle"][order]
    sig = np.full_like(az_mu, 6.0)
    for s in samples_1d:
        assert "Azimuth_S" not in s
        assert "TakeOffAngle_S" not in s
        az_ref, to_ref = _fold_spherical_angles(
            rng_ref.normal(az_mu, sig), rng_ref.normal(to_mu, sig)
        )
        assert np.array_equal(s["Azimuth"], az_ref.reshape(-1, 1))
        assert np.array_equal(s["TakeOffAngle"], to_ref.reshape(-1, 1))

    # 2. Unperturbed matrices bit-identical to direct station_angles
    a_pol, _, _ = polarity_matrix(ev_1d, location_samples=False)
    ref_pol = np.concatenate(
        [
            station_angles(ev_1d["PPolarity"]["Stations"], "p")
            * ev_1d["PPolarity"]["Measured"],
            station_angles(ev_1d["SHPolarity"]["Stations"], "sh")
            * ev_1d["SHPolarity"]["Measured"],
        ],
        axis=0,
    )
    assert np.array_equal(a_pol[:, 0, :], ref_pol)

    a_amp, _, _ = amplitude_matrix(ev_1d, location_samples=False)
    ref_amp = np.concatenate(
        [
            station_angles(ev_1d["PAmplitude"]["Stations"], "p"),
            station_angles(ev_1d["SHAmplitude"]["Stations"], "sh"),
        ],
        axis=0,
    )
    assert np.array_equal(a_amp[:, 0, :], ref_amp)

    a1_rat, a2_rat, _, _, _ = amplitude_ratio_matrix(ev_1d, location_samples=False)
    ref_a1 = np.concatenate(
        [
            station_angles(ev_1d["P/SHAmplitudeRatio"]["Stations"], "p"),
            station_angles(ev_1d["P/SVAmplitudeRatio"]["Stations"], "p"),
        ],
        axis=0,
    )
    ref_a2 = np.concatenate(
        [
            station_angles(ev_1d["P/SHAmplitudeRatio"]["Stations"], "sh"),
            station_angles(ev_1d["P/SVAmplitudeRatio"]["Stations"], "sv"),
        ],
        axis=0,
    )
    assert np.array_equal(a1_rat[:, 0, :], ref_a1)
    assert np.array_equal(a2_rat[:, 0, :], ref_a2)

    # 3. Adding Azimuth_S/TakeOffAngle_S preserves P-phase draws bit-for-bit
    ev_3d = copy.deepcopy(ev_1d)
    for key in ("P/SHAmplitudeRatio", "P/SVAmplitudeRatio"):
        st = ev_3d[key]["Stations"]
        st["Azimuth_S"] = (st["Azimuth"] + 4.5) % 360.0
        st["TakeOffAngle_S"] = st["TakeOffAngle"] - 7.0

    rng_b = location_sample_rng(42, ev_3d["UID"])
    samples_3d = build_location_samples_from_errors(
        ev_3d, rng=rng_b, n_samples=16, azimuth_error=6.0, takeoff_error=6.0
    )
    assert samples_3d is not None and len(samples_3d) == 16
    for s1, s3 in zip(samples_1d, samples_3d):
        assert "Azimuth_S" in s3 and "TakeOffAngle_S" in s3
        assert np.array_equal(s1["Azimuth"], s3["Azimuth"])
        assert np.array_equal(s1["TakeOffAngle"], s3["TakeOffAngle"])

    # PPolarity-only slice stays bit-identical
    ev_p_1d = {"UID": ev_1d["UID"], "PPolarity": copy.deepcopy(ev_1d["PPolarity"])}
    ev_p_3d = {"UID": ev_3d["UID"], "PPolarity": copy.deepcopy(ev_3d["PPolarity"])}
    ap_1d, _, _ = polarity_matrix(ev_p_1d, location_samples=samples_1d)
    ap_3d, _, _ = polarity_matrix(ev_p_3d, location_samples=samples_3d)
    assert np.array_equal(ap_1d, ap_3d)


def test_amplitude_ratio_unperturbed_phase_dispatch():
    """P/SH, P/SV, and SH/SV ratios evaluate P at (Az, TO) and S at (Az_S, TO_S)."""
    names = ["ST0", "ST1", "ST2", "ST3", "ST4"]
    az_p = np.array([20.0, 95.0, 175.0, 240.0, 315.0])
    to_p = np.array([155.0, 130.0, 105.0, 80.0, 145.0])
    az_s = (az_p + np.array([5.0, -7.0, 8.0, -4.0, 6.0])) % 360.0
    to_s = to_p + np.array([-10.0, 9.0, -12.0, 11.0, -8.0])

    stations = {
        "Name": names,
        "Azimuth": az_p,
        "TakeOffAngle": to_p,
        "Azimuth_S": az_s,
        "TakeOffAngle_S": to_s,
    }
    p_dict = {"Azimuth": az_p, "TakeOffAngle": to_p}
    s_dict = {"Azimuth": az_s, "TakeOffAngle": to_s}

    for ratio_key, num_p, den_p, num_is_s, den_is_s in [
        ("P/SHAmplitudeRatio", "p", "sh", False, True),
        ("P/SVAmplitudeRatio", "p", "sv", False, True),
        ("SH/SVAmplitudeRatio", "sh", "sv", True, True),
    ]:
        ev = {
            ratio_key: {
                "Stations": copy.deepcopy(stations),
                "Measured": np.ones((len(names), 2)),
                "Error": np.full((len(names), 2), 0.1),
            }
        }
        a1, a2, _, _, _ = amplitude_ratio_matrix(ev, location_samples=False)
        exp_a1 = station_angles(s_dict if num_is_s else p_dict, num_p)
        exp_a2 = station_angles(s_dict if den_is_s else p_dict, den_p)
        np.testing.assert_allclose(a1[:, 0, :], exp_a1, atol=1e-14)
        np.testing.assert_allclose(a2[:, 0, :], exp_a2, atol=1e-14)

        # Confirm S denominator genuinely differs from P-angle evaluation
        wrong_a2 = station_angles(p_dict, den_p)
        assert np.max(np.abs(a2[:, 0, :] - wrong_a2)) > 1e-2


def test_polarity_and_amplitude_unperturbed_phase_dispatch():
    """PPolarity/PAmplitude use P angles; SH/SV polarity & amplitude use S angles."""
    names = ["ST0", "ST1", "ST2", "ST3"]
    az_p = np.array([30.0, 120.0, 215.0, 305.0])
    to_p = np.array([140.0, 110.0, 70.0, 160.0])
    az_s = (az_p + np.array([6.0, -8.0, 5.0, -7.0])) % 360.0
    to_s = to_p + np.array([-9.0, 12.0, -11.0, 7.0])

    stations = {
        "Name": names,
        "Azimuth": az_p,
        "TakeOffAngle": to_p,
        "Azimuth_S": az_s,
        "TakeOffAngle_S": to_s,
    }
    p_dict = {"Azimuth": az_p, "TakeOffAngle": to_p}
    s_dict = {"Azimuth": az_s, "TakeOffAngle": to_s}

    for key, phase, is_s in [
        ("PPolarity", "p", False),
        ("SHPolarity", "sh", True),
        ("SVPolarity", "sv", True),
    ]:
        ev = {
            key: {
                "Stations": copy.deepcopy(stations),
                "Measured": np.ones((4, 1)),
                "Error": np.full((4, 1), 0.1),
            }
        }
        a_pol, _, _ = polarity_matrix(ev, location_samples=False)
        exp = station_angles(s_dict if is_s else p_dict, phase)
        np.testing.assert_allclose(a_pol[:, 0, :], exp, atol=1e-14)
        if is_s:
            assert np.max(np.abs(a_pol[:, 0, :] - station_angles(p_dict, phase))) > 1e-2

    for key, phase, is_s in [
        ("PAmplitude", "p", False),
        ("SHAmplitude", "sh", True),
        ("SVAmplitude", "sv", True),
    ]:
        ev = {
            key: {
                "Stations": copy.deepcopy(stations),
                "Measured": np.ones((4, 1)),
                "Error": np.full((4, 1), 0.1),
            }
        }
        a_amp, _, _ = amplitude_matrix(ev, location_samples=False)
        exp = station_angles(s_dict if is_s else p_dict, phase)
        np.testing.assert_allclose(a_amp[:, 0, :], exp, atol=1e-14)
        if is_s:
            assert np.max(np.abs(a_amp[:, 0, :] - station_angles(p_dict, phase))) > 1e-2


def test_perturbed_phase_dispatch_and_station_subset_alignment():
    """Verify cross-key S-angle capture (when PPolarity omits _S), fallback for
    P-only stations, and exact per-sample index slicing in all matrix builders."""
    all_names = ["ST3", "ST0", "ST5", "ST1", "ST4", "ST2"]
    az_p_map = {"ST0": 15.0, "ST1": 70.0, "ST2": 135.0, "ST3": 195.0, "ST4": 260.0, "ST5": 330.0}
    to_p_map = {"ST0": 145.0, "ST1": 125.0, "ST2": 95.0, "ST3": 70.0, "ST4": 150.0, "ST5": 110.0}
    # ST0 intentionally has no S angles anywhere -> must fall back to P angles
    az_s_map = {"ST1": 76.0, "ST2": 129.0, "ST3": 203.0, "ST4": 254.0, "ST5": 337.0}
    to_s_map = {"ST1": 116.0, "ST2": 106.0, "ST3": 81.0, "ST4": 139.0, "ST5": 101.0}

    def _sub_stations(sub_names, include_s: bool) -> dict:
        d = {
            "Name": list(sub_names),
            "Azimuth": np.array([az_p_map[n] for n in sub_names]),
            "TakeOffAngle": np.array([to_p_map[n] for n in sub_names]),
        }
        if include_s:
            d["Azimuth_S"] = np.array([az_s_map[n] for n in sub_names])
            d["TakeOffAngle_S"] = np.array([to_s_map[n] for n in sub_names])
        return d

    psh_names = ["ST4", "ST1", "ST3"]
    psv_names = ["ST2", "ST5"]
    shpol_names = ["ST0", "ST3", "ST4"]
    shamp_names = ["ST1", "ST5"]

    ev = {
        "UID": "test_subset_3d",
        "PPolarity": {
            "Stations": _sub_stations(all_names, include_s=False),
            "Measured": np.ones((len(all_names), 1)),
            "Error": np.full((len(all_names), 1), 0.05),
        },
        "SHPolarity": {
            # Deliberately omits _S here; ST3/ST4 inherit _S from P/SHAmplitudeRatio,
            # while ST0 falls back to its P angles.
            "Stations": _sub_stations(shpol_names, include_s=False),
            "Measured": np.array([[1.0], [-1.0], [1.0]]),
            "Error": np.full((len(shpol_names), 1), 0.1),
        },
        "SHAmplitude": {
            "Stations": _sub_stations(shamp_names, include_s=False),
            "Measured": np.array([[1.5], [2.2]]),
            "Error": np.full((len(shamp_names), 1), 0.1),
        },
        "P/SHAmplitudeRatio": {
            "Stations": _sub_stations(psh_names, include_s=True),
            "Measured": np.array([[0.7, 1.0], [1.2, 1.0], [0.9, 1.0]]),
            "Error": np.full((len(psh_names), 2), 0.1),
        },
        "P/SVAmplitudeRatio": {
            "Stations": _sub_stations(psv_names, include_s=True),
            "Measured": np.array([[1.1, 1.0], [0.6, 1.0]]),
            "Error": np.full((len(psv_names), 2), 0.1),
        },
    }

    rng = location_sample_rng(123, ev["UID"])
    samples = build_location_samples_from_errors(
        ev, rng=rng, n_samples=12, azimuth_error=5.0, takeoff_error=5.0
    )
    assert samples is not None and len(samples) == 12

    # ST0 must have identical P and S angles in every sample
    for s in samples:
        idx0 = s["Name"].index("ST0")
        assert np.array_equal(s["Azimuth_S"][idx0], s["Azimuth"][idx0])
        assert np.array_equal(s["TakeOffAngle_S"][idx0], s["TakeOffAngle"][idx0])
        # ST1..ST5 must have distinct S angles captured from P/SH and P/SV
        for nm in ("ST1", "ST2", "ST3", "ST4", "ST5"):
            idx = s["Name"].index(nm)
            assert not np.isclose(s["TakeOffAngle_S"][idx, 0], s["TakeOffAngle"][idx, 0])

    # Check amplitude_ratio_matrix (P/SH + P/SV) against exact per-sample lookup
    a1_rat, a2_rat, _, _, _ = amplitude_ratio_matrix(ev, location_samples=samples)
    # Note: with location_samples, polarity/amplitude/ratio matrices order stations
    # by sample["Name"] order (sorted) within each key!
    psh_sorted = sorted(psh_names)
    psv_sorted = sorted(psv_names)
    assert a1_rat.shape == (len(psh_sorted) + len(psv_sorted), len(samples), 6)

    for k, s in enumerate(samples):
        name_to_idx = {nm: i for i, nm in enumerate(s["Name"])}
        idx_psh = [name_to_idx[nm] for nm in psh_sorted]
        idx_psv = [name_to_idx[nm] for nm in psv_sorted]

        exp_a1_psh = station_angles(
            {"Azimuth": s["Azimuth"][idx_psh], "TakeOffAngle": s["TakeOffAngle"][idx_psh]},
            "p",
        )
        exp_a2_psh = station_angles(
            {"Azimuth": s["Azimuth_S"][idx_psh], "TakeOffAngle": s["TakeOffAngle_S"][idx_psh]},
            "sh",
        )
        exp_a1_psv = station_angles(
            {"Azimuth": s["Azimuth"][idx_psv], "TakeOffAngle": s["TakeOffAngle"][idx_psv]},
            "p",
        )
        exp_a2_psv = station_angles(
            {"Azimuth": s["Azimuth_S"][idx_psv], "TakeOffAngle": s["TakeOffAngle_S"][idx_psv]},
            "sv",
        )
        np.testing.assert_allclose(a1_rat[:, k, :], np.vstack([exp_a1_psh, exp_a1_psv]), atol=1e-14)
        np.testing.assert_allclose(a2_rat[:, k, :], np.vstack([exp_a2_psh, exp_a2_psv]), atol=1e-14)

    # Check polarity_matrix (PPolarity + SHPolarity)
    a_pol, _, _ = polarity_matrix(ev, location_samples=samples)
    all_sorted = sorted(all_names)
    shpol_sorted = sorted(shpol_names)
    shpol_meas_sorted = ev["SHPolarity"]["Measured"][
        [shpol_names.index(nm) for nm in shpol_sorted]
    ]
    for k, s in enumerate(samples):
        name_to_idx = {nm: i for i, nm in enumerate(s["Name"])}
        idx_p = [name_to_idx[nm] for nm in all_sorted]
        idx_sh = [name_to_idx[nm] for nm in shpol_sorted]
        exp_p = station_angles(
            {"Azimuth": s["Azimuth"][idx_p], "TakeOffAngle": s["TakeOffAngle"][idx_p]},
            "p",
        )
        exp_sh = (
            station_angles(
                {"Azimuth": s["Azimuth_S"][idx_sh], "TakeOffAngle": s["TakeOffAngle_S"][idx_sh]},
                "sh",
            )
            * shpol_meas_sorted
        )
        np.testing.assert_allclose(a_pol[:, k, :], np.vstack([exp_p, exp_sh]), atol=1e-14)

    # Check amplitude_matrix (SHAmplitude)
    a_amp, _, _ = amplitude_matrix(ev, location_samples=samples)
    shamp_sorted = sorted(shamp_names)
    for k, s in enumerate(samples):
        name_to_idx = {nm: i for i, nm in enumerate(s["Name"])}
        idx_amp = [name_to_idx[nm] for nm in shamp_sorted]
        exp_amp = station_angles(
            {"Azimuth": s["Azimuth_S"][idx_amp], "TakeOffAngle": s["TakeOffAngle_S"][idx_amp]},
            "sh",
        )
        np.testing.assert_allclose(a_amp[:, k, :], exp_amp, atol=1e-14)


def test_correlated_perturbation_preserves_differential_refraction():
    """Shared (d_az, d_to) preserves (to_S - to_P) and (az_S - az_P) exactly on
    non-flipped draws."""
    az_p = np.array([25.0, 140.0, 260.0, 355.0])
    to_p = np.array([65.0, 95.0, 120.0, 80.0])
    d_az_true = np.array([3.5, -6.0, 7.25, 8.0])  # last one wraps across 360->3 deg
    d_to_true = np.array([-8.0, 10.5, -4.5, 6.0])
    az_s = (az_p + d_az_true) % 360.0
    to_s = to_p + d_to_true

    ev = {
        "UID": "test_diff_refraction",
        "P/SHAmplitudeRatio": {
            "Stations": {
                "Name": [f"ST{i}" for i in range(4)],
                "Azimuth": az_p,
                "TakeOffAngle": to_p,
                "Azimuth_S": az_s,
                "TakeOffAngle_S": to_s,
            },
            "Measured": np.ones((4, 1)),
            "Error": np.full((4, 1), 0.1),
        },
    }

    rng = location_sample_rng(999, ev["UID"])
    samples = build_location_samples_from_errors(
        ev, rng=rng, n_samples=64, azimuth_error=4.0, takeoff_error=4.0
    )
    assert samples is not None

    for s in samples:
        got_to_p = s["TakeOffAngle"].ravel()
        got_to_s = s["TakeOffAngle_S"].ravel()
        got_az_p = s["Azimuth"].ravel()
        got_az_s = s["Azimuth_S"].ravel()
        # Because to_p in [65, 120] and sigma=4, draws stay well inside (0, 180)
        np.testing.assert_allclose(got_to_s - got_to_p, d_to_true, atol=1e-12)
        np.testing.assert_allclose(
            _wrap_diff_deg(got_az_s, got_az_p), d_az_true, atol=1e-12
        )


def test_correlated_pole_folding_zenith_and_nadir():
    """Verify exact 3D NED unit vector continuity for BOTH P and S across
    zenith (180 deg) and nadir (0 deg) poles, including asymmetric crossings
    where only one of P or S crosses the pole."""
    # Stations 0, 1 near zenith; stations 2, 3 near nadir
    az_p = np.array([30.0, 150.0, 210.0, 340.0])
    to_p = np.array([176.0, 179.0, 4.0, 1.0])
    az_s = np.array([35.0, 145.0, 215.0, 335.0])
    to_s = np.array([179.0, 176.0, 1.0, 4.0])

    ev = {
        "UID": "test_3d_poles",
        "P/SHAmplitudeRatio": {
            "Stations": {
                "Name": ["ST0", "ST1", "ST2", "ST3"],
                "Azimuth": az_p,
                "TakeOffAngle": to_p,
                "Azimuth_S": az_s,
                "TakeOffAngle_S": to_s,
            },
            "Measured": np.ones((4, 1)),
            "Error": np.full((4, 1), 0.1),
        },
    }

    # Controlled shared shifts (d_az, d_to):
    # draw 0: d_to = +3 -> ST0: P=179 (no flip), S=182 (flip!); ST1: P=182 (flip!), S=179 (no flip)
    # draw 1: d_to = +8 -> ST0, ST1: both P and S flip across zenith
    # draw 2: d_to = -3 -> ST2: P=1 (no flip), S=-2 (flip!); ST3: P=-2 (flip!), S=1 (no flip)
    # draw 3: d_to = -8 -> ST2, ST3: both P and S flip across nadir
    d_az_draws = np.array([
        [2.0, -3.0, 4.0, -5.0],
        [-1.0, 5.0, -2.0, 3.0],
        [6.0, -4.0, 1.5, -2.5],
        [-5.0, 2.5, -3.5, 4.5],
    ])
    d_to_draws = np.array([
        [3.0, 3.0, 0.0, 0.0],
        [8.0, 8.0, 0.0, 0.0],
        [0.0, 0.0, -3.0, -3.0],
        [0.0, 0.0, -8.0, -8.0],
    ])

    raw_az_p = az_p[None, :] + d_az_draws
    raw_to_p = to_p[None, :] + d_to_draws
    raw_az_s = az_s[None, :] + d_az_draws
    raw_to_s = to_s[None, :] + d_to_draws

    samples = build_location_samples_from_errors(
        ev,
        rng=_FixedDrawRNG(raw_az_p, raw_to_p),
        n_samples=len(d_to_draws),
        azimuth_error=1.0,
        takeoff_error=1.0,
    )
    assert samples is not None and len(samples) == 4

    for k, s in enumerate(samples):
        got_az_p = s["Azimuth"].ravel()
        got_to_p = s["TakeOffAngle"].ravel()
        got_az_s = s["Azimuth_S"].ravel()
        got_to_s = s["TakeOffAngle_S"].ravel()

        assert np.all((got_to_p >= 0.0) & (got_to_p <= 180.0))
        assert np.all((got_az_p >= 0.0) & (got_az_p < 360.0))
        assert np.all((got_to_s >= 0.0) & (got_to_s <= 180.0))
        assert np.all((got_az_s >= 0.0) & (got_az_s < 360.0))

        # Exact 3D ray unit vector equivalence for both P and S
        np.testing.assert_allclose(
            _ray_vec_ned(got_az_p, got_to_p),
            _ray_vec_ned(raw_az_p[k], raw_to_p[k]),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            _ray_vec_ned(got_az_s, got_to_s),
            _ray_vec_ned(raw_az_s[k], raw_to_s[k]),
            atol=1e-14,
        )

    # Explicit asymmetric-crossing assertions:
    # Draw 0, ST0: P=179 (az=32), S=182->178 (az=37+180=217)
    np.testing.assert_allclose(samples[0]["TakeOffAngle"][0, 0], 179.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["Azimuth"][0, 0], 32.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["TakeOffAngle_S"][0, 0], 178.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["Azimuth_S"][0, 0], 217.0, atol=1e-12)

    # Draw 0, ST1: P=182->178 (az=147+180=327), S=179 (az=142)
    np.testing.assert_allclose(samples[0]["TakeOffAngle"][1, 0], 178.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["Azimuth"][1, 0], 327.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["TakeOffAngle_S"][1, 0], 179.0, atol=1e-12)
    np.testing.assert_allclose(samples[0]["Azimuth_S"][1, 0], 142.0, atol=1e-12)

    # Draw 2, ST2: P=1 (az=211.5), S=-2->2 (az=216.5+180=36.5)
    np.testing.assert_allclose(samples[2]["TakeOffAngle"][2, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(samples[2]["Azimuth"][2, 0], 211.5, atol=1e-12)
    np.testing.assert_allclose(samples[2]["TakeOffAngle_S"][2, 0], 2.0, atol=1e-12)
    np.testing.assert_allclose(samples[2]["Azimuth_S"][2, 0], 36.5, atol=1e-12)


def test_partial_nan_s_angles_fallback():
    """Stations with NaN in Azimuth_S/TakeOffAngle_S fall back cleanly to P angles."""
    az_p = np.array([40.0, 130.0, 250.0])
    to_p = np.array([140.0, 100.0, 75.0])
    az_s = np.array([45.0, np.nan, 256.0])
    to_s = np.array([130.0, np.nan, 83.0])

    ev = {
        "UID": "test_nan_s",
        "P/SHAmplitudeRatio": {
            "Stations": {
                "Name": ["ST0", "ST1", "ST2"],
                "Azimuth": az_p,
                "TakeOffAngle": to_p,
                "Azimuth_S": az_s,
                "TakeOffAngle_S": to_s,
            },
            "Measured": np.ones((3, 1)),
            "Error": np.full((3, 1), 0.1),
        },
    }

    # Unperturbed
    a1, a2, _, _, _ = amplitude_ratio_matrix(ev, location_samples=False)
    assert np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))
    eff_az_s = np.array([45.0, 130.0, 256.0])
    eff_to_s = np.array([130.0, 100.0, 83.0])
    np.testing.assert_allclose(
        a2[:, 0, :],
        station_angles({"Azimuth": eff_az_s, "TakeOffAngle": eff_to_s}, "sh"),
        atol=1e-14,
    )

    # Perturbed
    rng = location_sample_rng(77, ev["UID"])
    samples = build_location_samples_from_errors(
        ev, rng=rng, n_samples=8, azimuth_error=4.0, takeoff_error=4.0
    )
    assert samples is not None
    for s in samples:
        assert np.all(np.isfinite(s["Azimuth_S"]))
        assert np.all(np.isfinite(s["TakeOffAngle_S"]))
        # ST1 fell back to P angles
        assert np.array_equal(s["Azimuth_S"][1], s["Azimuth"][1])
        assert np.array_equal(s["TakeOffAngle_S"][1], s["TakeOffAngle"][1])
    a1_p, a2_p, _, _, _ = amplitude_ratio_matrix(ev, location_samples=samples)
    assert np.all(np.isfinite(a1_p)) and np.all(np.isfinite(a2_p))


if __name__ == "__main__":
    test_backwards_compat_no_s_angles_bit_identical()
    test_amplitude_ratio_unperturbed_phase_dispatch()
    test_polarity_and_amplitude_unperturbed_phase_dispatch()
    test_perturbed_phase_dispatch_and_station_subset_alignment()
    test_correlated_perturbation_preserves_differential_refraction()
    test_correlated_pole_folding_zenith_and_nadir()
    test_partial_nan_s_angles_fallback()
    print("ALL PHASE-SPECIFIC ANGLE TESTS PASSED (7/7)")
