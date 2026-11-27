"""
Data preparation utilities for SMC-based MT inversion.

Provides:
    - polarity_matrix
    - amplitude_matrix
    - amplitude_ratio_matrix

These mirror the corresponding helpers in MTfit.inversion but use ndarrays.
"""

from __future__ import annotations

import hashlib
import operator
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .forward_model import station_angles


def location_sample_rng(
    base_seed: int, event_uid: Any
) -> np.random.Generator:
    """Deterministic per-event RNG for location-sample draws.

    Seeds from ``(base_seed, sha256(event_uid))`` so the realization depends
    only on the event identity and the base seed -- not on how many events
    were processed before this one, nor on batch composition. This keeps the
    unbatched and batched samplers bit-identical for the same event and makes
    location samples independent across events even when every event is run
    with the same ``base_seed``.
    """
    digest = hashlib.sha256(str(event_uid).encode("utf-8")).digest()
    uid_words = [
        int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)
    ]
    entropy = [int(base_seed) & 0xFFFFFFFF, *uid_words]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def _fold_spherical_angles(
    az_deg: np.ndarray,
    to_deg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Wrap (azimuth, takeoff) into [0, 360) x [0, 180] smoothly across poles.

    Take-off angles crossing the 0/180 poles (mod-360 > 180) fold back into
    [0, 180] AND flip azimuth by +180 deg so the 3D ray unit vector continues
    smoothly across the pole without reflecting back onto the same azimuth.
    Non-flipped angles (0 <= to <= 180) are bit-identical to mod-360 wrapping.
    """
    to_mod = np.mod(to_deg, 360.0)
    flipped = to_mod > 180.0
    to_folded = np.where(flipped, 360.0 - to_mod, to_mod)
    az_folded = np.mod(np.where(flipped, az_deg + 180.0, az_deg), 360.0)
    return az_folded, to_folded


def _angles_for_phase(
    stations_or_sample: Dict[str, Any],
    phase: str,
) -> np.ndarray:
    """Compute station MT coefficients, dispatching S phases to optional
    ``Azimuth_S`` / ``TakeOffAngle_S`` when present (falling back to P angles
    for any missing or non-finite entries)."""
    phase_clean = phase.strip().lower()
    if (
        phase_clean.startswith("s")
        and stations_or_sample.get("Azimuth_S") is not None
        and stations_or_sample.get("TakeOffAngle_S") is not None
    ):
        az_s = np.asarray(stations_or_sample["Azimuth_S"], dtype=float)
        to_s = np.asarray(stations_or_sample["TakeOffAngle_S"], dtype=float)
        if not (np.all(np.isfinite(az_s)) and np.all(np.isfinite(to_s))):
            az_p = np.asarray(stations_or_sample["Azimuth"], dtype=float)
            to_p = np.asarray(stations_or_sample["TakeOffAngle"], dtype=float)
            valid = np.isfinite(az_s) & np.isfinite(to_s)
            az_s = np.where(valid, az_s, az_p)
            to_s = np.where(valid, to_s, to_p)
        return station_angles({"Azimuth": az_s, "TakeOffAngle": to_s}, phase)
    return station_angles(stations_or_sample, phase)


def build_location_samples_from_errors(
    data: Dict[str, Any],
    rng: Optional[np.random.Generator] = None,
    n_samples: int = 20,
    azimuth_error: Optional[float] = None,
    takeoff_error: Optional[float] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Construct MTfit-style ``location_samples`` from per-station azimuth and
    take-off angle errors, if present.

    The function scans all entries in an event dictionary for ``"Stations"``
    sub-dictionaries with ``"Azimuth"`` and ``"TakeOffAngle"`` (degrees).

    Uncertainties can be supplied in two ways:

    1. Globally, via the ``azimuth_error`` and ``takeoff_error`` keyword
       arguments (1σ in degrees). When provided, the same uncertainties
       are applied to all stations.
    2. Per station set, via optional ``"Azimuth_err"`` and ``"TakeOff_err"``
       arrays in each ``"Stations"`` dict (legacy behaviour).

    If no non-zero uncertainties are found (globally or per station), the
    function returns ``None`` and downstream code should treat locations as
    exact.

    If no non-zero errors are found in the event, ``None`` is returned and
    downstream code can behave as if locations are perfect.

    Parameters
    ----------
    data
        Event dictionary (typically already filtered by inversion options).
    rng
        NumPy random number generator used for sampling. If ``None``, a new
        :func:`numpy.random.default_rng` instance is created.
    n_samples
        Number of location samples to draw per station. If ``n_samples <= 0``,
        ``None`` is returned.

    Returns
    -------
    list of dict or None
        A ``location_samples`` list compatible with :func:`polarity_matrix`
        and :func:`amplitude_ratio_matrix`, or ``None`` if no usable errors
        are present.
    """
    if n_samples <= 0:
        return None

    if rng is None:
        rng = np.random.default_rng()

    station_info: Dict[str, Dict[str, Optional[float]]] = {}
    any_nonzero = False
    any_s_angles = False

    for key, value in data.items():
        if not isinstance(value, dict):
            continue

        stations = value.get("Stations")
        if not isinstance(stations, dict):
            continue

        names = stations.get("Name")
        if names is None:
            continue

        az = np.asarray(stations["Azimuth"], dtype=float).reshape(-1)
        to = np.asarray(stations["TakeOffAngle"], dtype=float).reshape(-1)

        if len(names) != az.shape[0] or len(names) != to.shape[0]:
            # Skip malformed station sets rather than failing the whole event.
            continue

        has_s_here = False
        if (
            stations.get("Azimuth_S") is not None
            and stations.get("TakeOffAngle_S") is not None
        ):
            az_s_arr = np.asarray(stations["Azimuth_S"], dtype=float).reshape(-1)
            to_s_arr = np.asarray(stations["TakeOffAngle_S"], dtype=float).reshape(-1)
            if az_s_arr.shape[0] == az.shape[0] and to_s_arr.shape[0] == to.shape[0]:
                has_s_here = True
                any_s_angles = True

        # Prefer global errors if provided; otherwise fall back to per-station
        # Azimuth_err/TakeOff_err fields for backwards compatibility.
        if azimuth_error is not None or takeoff_error is not None:
            az_e = float(azimuth_error) if azimuth_error is not None else 0.0
            to_e = float(takeoff_error) if takeoff_error is not None else 0.0
            az_err = np.full_like(az, az_e, dtype=float)
            to_err = np.full_like(to, to_e, dtype=float)
            if np.any(az_err != 0.0) or np.any(to_err != 0.0):
                any_nonzero = True
        else:
            has_az_err = "Azimuth_err" in stations
            has_to_err = "TakeOff_err" in stations

            if has_az_err and has_to_err:
                az_err = np.asarray(stations["Azimuth_err"], dtype=float).reshape(-1)
                to_err = np.asarray(stations["TakeOff_err"], dtype=float).reshape(-1)

                if az_err.shape[0] != az.shape[0] or to_err.shape[0] != to.shape[0]:
                    # Mismatched error shapes: treat as no uncertainty for this set.
                    az_err = np.zeros_like(az)
                    to_err = np.zeros_like(to)
                else:
                    if np.any(az_err != 0.0) or np.any(to_err != 0.0):
                        any_nonzero = True
            else:
                # If either error array is missing, treat both angles as exact.
                az_err = np.zeros_like(az)
                to_err = np.zeros_like(to)

        for idx_s, (name, az0, to0, az_e, to_e) in enumerate(
            zip(names, az, to, az_err, to_err)
        ):
            if (
                has_s_here
                and np.isfinite(az_s_arr[idx_s])
                and np.isfinite(to_s_arr[idx_s])
            ):
                az_s0: Optional[float] = float(az_s_arr[idx_s])
                to_s0: Optional[float] = float(to_s_arr[idx_s])
            else:
                az_s0 = None
                to_s0 = None
            if name not in station_info:
                station_info[name] = {
                    "az": float(az0),
                    "to": float(to0),
                    "az_s": az_s0,
                    "to_s": to_s0,
                    "az_err": float(az_e),
                    "to_err": float(to_e),
                }
            else:
                info = station_info[name]
                # Keep mean from first occurrence; accumulate maximum error.
                info["az_err"] = max(float(info["az_err"]), float(az_e))
                info["to_err"] = max(float(info["to_err"]), float(to_e))
                # Capture S angles if an earlier key (e.g. PPolarity) omitted them.
                if has_s_here and info["az_s"] is None:
                    info["az_s"] = az_s0
                    info["to_s"] = to_s0
                if az_e != 0.0 or to_e != 0.0:
                    any_nonzero = True

    if not station_info or not any_nonzero:
        return None

    # Build base arrays (sorted by station name for deterministic ordering)
    station_names = sorted(station_info.keys())
    n_sta = len(station_names)
    az_mu = np.empty(n_sta, dtype=float)
    to_mu = np.empty(n_sta, dtype=float)
    az_sig = np.empty(n_sta, dtype=float)
    to_sig = np.empty(n_sta, dtype=float)
    if any_s_angles:
        az_s_mu = np.empty(n_sta, dtype=float)
        to_s_mu = np.empty(n_sta, dtype=float)

    for i, name in enumerate(station_names):
        info = station_info[name]
        az_mu[i] = float(info["az"])
        to_mu[i] = float(info["to"])
        az_sig[i] = float(info["az_err"])
        to_sig[i] = float(info["to_err"])
        if any_s_angles:
            az_s_mu[i] = float(info["az_s"]) if info["az_s"] is not None else az_mu[i]
            to_s_mu[i] = float(info["to_s"]) if info["to_s"] is not None else to_mu[i]

    samples: List[Dict[str, Any]] = []
    for _ in range(n_samples):
        # Sample with Gaussian noise; zero sigma yields the exact mean.
        # Sampling around (az_mu, to_mu) preserves exact bit-for-bit RNG
        # equivalence with legacy 1D draws when no S-phase angles are provided.
        az_raw = rng.normal(az_mu, az_sig)
        to_raw = rng.normal(to_mu, to_sig)

        az_sample, to_sample = _fold_spherical_angles(az_raw, to_raw)

        sample_dict: Dict[str, Any] = {
            "Name": list(station_names),
            "Azimuth": az_sample.reshape(-1, 1),
            "TakeOffAngle": to_sample.reshape(-1, 1),
        }
        if any_s_angles:
            # Share the exact same per-station (d_az, d_to) perturbation between
            # P and S so they co-vary physically while preserving true 3D
            # differential refraction (to_S - to_P, az_S - az_P).
            d_az = az_raw - az_mu
            d_to = to_raw - to_mu
            az_s_sample, to_s_sample = _fold_spherical_angles(
                az_s_mu + d_az, to_s_mu + d_to
            )
            sample_dict["Azimuth_S"] = az_s_sample.reshape(-1, 1)
            sample_dict["TakeOffAngle_S"] = to_s_sample.reshape(-1, 1)

        samples.append(sample_dict)

    return samples


def polarity_matrix(
    data: Dict[str, Any],
    location_samples: Any = False,
) -> Tuple[np.ndarray, np.ndarray, Union[np.ndarray, float]]:
    """
    Generate the polarity observation matrices from an event data dictionary.

    Parameters
    ----------
    data
        Event data dictionary with keys like 'PPolarity', 'SHPolarity', 'SVPolarity'.
    location_samples
        Optional list of location scatter samples (as in MTfit). If provided,
        the station sets are intersected and expanded over samples.

    Returns
    -------
    a : np.ndarray or bool
        Station-angle MT coefficients multiplied by the observed polarities.
        Shape (N_obs, N_loc_samples_or_1, 6).
    error : np.ndarray or bool
        Fractional uncertainty per observation, shape (N_obs,).
    incorrect_polarity_prob : np.ndarray or float
        Per-observation probability of polarity flip, or 0 if not provided.
        Experimental: read from the optional ``IncorrectPolarityProbability``
        field and zero by default, so the mixture term in the polarity
        likelihood is disabled unless that field is supplied.
    """
    a = False
    _a = False
    error = False
    incorrect_polarity_prob: Union[np.ndarray, float] = 0

    if location_samples:
        original_samples = [u.copy() for u in location_samples]

    # Find all polarity keys (excluding probability variants)
    for key in sorted(
        u for u in data.keys() if "polarity" in u.lower() and "prob" not in u.lower()
    ):
        mode = key.lower().split("polarity")[0]

        if location_samples:
            location_samples = [u.copy() for u in original_samples]
            selected_stations = sorted(
                list(
                    set(location_samples[0]["Name"])
                    & set(data[key]["Stations"]["Name"])
                )
            )
            n_stations = len(selected_stations)
            indices = [location_samples[0]["Name"].index(u) for u in selected_stations]
            angles = np.zeros((n_stations, len(location_samples), 6), dtype=float)
            for i, sample in enumerate(location_samples):
                sample["Name"] = operator.itemgetter(*indices)(sample["Name"])
                sample["TakeOffAngle"] = sample["TakeOffAngle"][indices]
                sample["Azimuth"] = sample["Azimuth"][indices]
                if (
                    sample.get("TakeOffAngle_S") is not None
                    and sample.get("Azimuth_S") is not None
                ):
                    sample["TakeOffAngle_S"] = np.asarray(sample["TakeOffAngle_S"])[indices]
                    sample["Azimuth_S"] = np.asarray(sample["Azimuth_S"])[indices]
                angles[:, i, :] = _angles_for_phase(sample, mode)
            angles = np.asarray(angles, dtype=float)

            # Fix for station order change with location samples
            indices = [data[key]["Stations"]["Name"].index(u) for u in selected_stations]
            measured = data[key]["Measured"][indices]
            _error = np.asarray(data[key]["Error"][indices], dtype=float).flatten()

            if "IncorrectPolarityProbability" in data[key]:
                _incorrect_polarity_prob = np.asarray(
                    data[key]["IncorrectPolarityProbability"][indices], dtype=float
                ).flatten()
            else:
                _incorrect_polarity_prob = np.asarray([0.0], dtype=float)
        else:
            n_stations = int(np.prod(np.asarray(data[key]["Stations"]["TakeOffAngle"]).shape))
            angles = np.zeros((n_stations, 1, 6), dtype=float)
            angles[:, 0, :] = _angles_for_phase(data[key]["Stations"], mode)
            measured = data[key]["Measured"]
            _error = np.asarray(data[key]["Error"], dtype=float).flatten()
            if "IncorrectPolarityProbability" in data[key]:
                _incorrect_polarity_prob = np.asarray(
                    data[key]["IncorrectPolarityProbability"], dtype=float
                ).flatten()
            else:
                _incorrect_polarity_prob = np.asarray([0.0], dtype=float)

        # If angles have multiple dimensions (location samples), expand measurements
        if angles.ndim > 2:
            measured = np.asarray(measured, dtype=float)
            measured = np.expand_dims(measured, 1)

        if not _a:
            _a = True
            a = angles * measured
            error = _error
            incorrect_polarity_prob = _incorrect_polarity_prob
        else:
            a = np.append(a, angles * measured, axis=0)
            error = np.append(error, _error, axis=0)
            if len(_incorrect_polarity_prob) != n_stations:
                _incorrect_polarity_prob = np.kron(
                    _incorrect_polarity_prob, np.ones(n_stations)
                )
            incorrect_polarity_prob = np.append(
                incorrect_polarity_prob, _incorrect_polarity_prob, axis=0
            )

    if isinstance(incorrect_polarity_prob, np.ndarray) and np.sum(
        np.abs(incorrect_polarity_prob)
    ) == 0:
        incorrect_polarity_prob = 0.0

    return a, error, incorrect_polarity_prob


def amplitude_matrix(
    data: Dict[str, Any],
    location_samples: Any = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate absolute amplitude observation matrices from an event dictionary.

    This function supports keys like 'PAmplitude', 'SHAmplitude', 'SVAmplitude'
    (and potential RMS/Q variants), i.e. keys that contain 'Amplitude' but not
    'AmplitudeRatio'.

    Parameters
    ----------
    data
        Event data dictionary.
    location_samples
        Optional list of location scatter samples (as in MTfit).

    Returns
    -------
    a : np.ndarray
        Station MT coefficients for the given phase, shape
        (N_obs, N_loc_samples_or_1, 6).
    amplitude : np.ndarray
        Observed absolute amplitudes, shape (N_obs,).
    percentage_error : np.ndarray
        Fractional errors on amplitudes (1σ), shape (N_obs,).
    """
    angles_list: List[np.ndarray] = []
    amplitude_list: List[np.ndarray] = []
    perc_err_list: List[np.ndarray] = []

    if location_samples:
        original_samples = [u.copy() for u in location_samples]

    # Select amplitude keys that are not amplitude ratios
    for key in sorted(
        u
        for u in data.keys()
        if "amplitude" in u.lower() and "amplituderatio" not in u.lower()
    ):
        key_lower = key.lower()
        phase = key_lower.replace("_", "").split("amplitude")[0]
        phase = phase.rstrip("rms")
        phase = phase.rstrip("q")
        phase = phase.replace("_", "")
        if not phase:
            continue

        if location_samples:
            location_samples = [u.copy() for u in original_samples]
            selected_stations = sorted(
                list(
                    set(location_samples[0]["Name"])
                    & set(data[key]["Stations"]["Name"])
                )
            )
            indices = [location_samples[0]["Name"].index(u) for u in selected_stations]
            angles = np.zeros(
                (len(selected_stations), len(location_samples), 6), dtype=float
            )
            for i, sample in enumerate(location_samples):
                sample["Name"] = operator.itemgetter(*indices)(sample["Name"])
                sample["TakeOffAngle"] = sample["TakeOffAngle"][indices]
                sample["Azimuth"] = sample["Azimuth"][indices]
                if (
                    sample.get("TakeOffAngle_S") is not None
                    and sample.get("Azimuth_S") is not None
                ):
                    sample["TakeOffAngle_S"] = np.asarray(sample["TakeOffAngle_S"])[indices]
                    sample["Azimuth_S"] = np.asarray(sample["Azimuth_S"])[indices]
                angles[:, i, :] = _angles_for_phase(sample, phase)
            angles = np.asarray(angles, dtype=float)

            data_indices = [
                data[key]["Stations"]["Name"].index(u) for u in selected_stations
            ]
            measured = np.asarray(data[key]["Measured"][data_indices], dtype=float)
            error = np.asarray(data[key]["Error"][data_indices], dtype=float)
        else:
            n_stations = int(
                np.prod(np.asarray(data[key]["Stations"]["TakeOffAngle"]).shape)
            )
            angles = np.zeros((n_stations, 1, 6), dtype=float)
            angles[:, 0, :] = _angles_for_phase(data[key]["Stations"], phase)
            angles = np.asarray(angles, dtype=float)
            measured = np.asarray(data[key]["Measured"], dtype=float)
            error = np.asarray(data[key]["Error"], dtype=float)

        measured = np.asarray(measured, dtype=float).reshape(-1)
        error = np.asarray(error, dtype=float).reshape(-1)

        amp_meas = np.abs(measured).astype(float)
        safe_amp = np.clip(amp_meas, 1e-12, np.inf)
        frac_err = (np.abs(error) / safe_amp).astype(float)

        angles_list.append(angles)
        amplitude_list.append(amp_meas)
        perc_err_list.append(frac_err)

    if not angles_list:
        raise ValueError("No absolute amplitude data found in event.")

    a = np.concatenate(angles_list, axis=0)
    amplitude = np.concatenate(amplitude_list, axis=0)
    percentage_error = np.concatenate(perc_err_list, axis=0)

    return a, amplitude, percentage_error


def amplitude_ratio_matrix(
    data: Dict[str, Any],
    location_samples: Any = False,
    return_metadata: bool = False,
) -> Union[
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]],
]:
    """
    Generate amplitude ratio observation matrices from an event data dictionary.

    This function supports keys like 'P/SHAmplitudeRatio', 'P/SVAmplitudeRatio',
    'SH/SVAmplitudeRatio' (and their RMS/Q variants).

    Parameters
    ----------
    data
        Event data dictionary.
    location_samples
        Optional list of location scatter samples (as in MTfit).
    return_metadata
        If True, also return observation-order metadata with station names,
        nominal azimuth/takeoff, and ratio keys.

    Returns
    -------
    a1 : np.ndarray
        Station MT coefficients for ratio numerator, shape (N_obs, N_loc_samples_or_1, 6).
    a2 : np.ndarray
        Station MT coefficients for ratio denominator, shape (N_obs, N_loc_samples_or_1, 6).
    amplitude_ratio : np.ndarray
        Observed |numerator/denominator| ratios, shape (N_obs,).
    percentage_error1 : np.ndarray
        Fractional errors on numerator amplitudes, shape (N_obs,).
    percentage_error2 : np.ndarray
        Fractional errors on denominator amplitudes, shape (N_obs,).
    metadata : dict, optional
        Returned only when ``return_metadata=True``. Keys are ``station_names``,
        ``azimuth``, ``takeoff``, and ``ratio_key``.
    """
    a = False
    a1 = False
    a2 = False
    percentage_error1 = False
    percentage_error2 = False
    amplitude_ratio = False
    metadata_parts: Dict[str, List[np.ndarray]] = {
        "station_names": [],
        "azimuth": [],
        "takeoff": [],
        "ratio_key": [],
    }

    if location_samples:
        original_samples = [u.copy() for u in location_samples]

    for key in sorted(
        u for u in data.keys() if "amplituderatio" in u.lower() or "amplitude_ratio" in u.lower()
    ):
        phase = key.replace("_", "").lower().split("amplituderatio")[0]
        phase = phase.rstrip("rms")
        phase = phase.rstrip("q")
        phase = phase.replace("_", "")

        if location_samples:
            location_samples = [u.copy() for u in original_samples]
            selected_stations = sorted(
                list(
                    set(location_samples[0]["Name"])
                    & set(data[key]["Stations"]["Name"])
                )
            )
            indices = [location_samples[0]["Name"].index(u) for u in selected_stations]
            angles1 = np.zeros(
                (len(selected_stations), len(location_samples), 6), dtype=float
            )
            angles2 = np.zeros_like(angles1)
            for i, sample in enumerate(location_samples):
                sample["Name"] = operator.itemgetter(*indices)(sample["Name"])
                sample["TakeOffAngle"] = sample["TakeOffAngle"][indices]
                sample["Azimuth"] = sample["Azimuth"][indices]
                if (
                    sample.get("TakeOffAngle_S") is not None
                    and sample.get("Azimuth_S") is not None
                ):
                    sample["TakeOffAngle_S"] = np.asarray(sample["TakeOffAngle_S"])[indices]
                    sample["Azimuth_S"] = np.asarray(sample["Azimuth_S"])[indices]
                num_phase, den_phase = phase.split("/")
                angles1[:, i, :] = _angles_for_phase(sample, num_phase)
                angles2[:, i, :] = _angles_for_phase(sample, den_phase)
            angles1 = np.asarray(angles1, dtype=float)
            angles2 = np.asarray(angles2, dtype=float)
            angles = [angles1, angles2]
            indices = [data[key]["Stations"]["Name"].index(u) for u in selected_stations]
            _measured = np.asarray(data[key]["Measured"][indices], dtype=float)
            error = np.asarray(data[key]["Error"][indices], dtype=float)
            meta_names = np.asarray(selected_stations, dtype=object)
            meta_az = np.asarray(data[key]["Stations"]["Azimuth"], dtype=float).reshape(-1)[indices]
            meta_to = np.asarray(data[key]["Stations"]["TakeOffAngle"], dtype=float).reshape(-1)[indices]
        else:
            n_stations = int(np.prod(np.asarray(data[key]["Stations"]["TakeOffAngle"]).shape))
            angles1 = np.zeros((n_stations, 1, 6), dtype=float)
            angles2 = np.zeros((n_stations, 1, 6), dtype=float)
            num_phase, den_phase = phase.split("/")
            angles1[:, 0, :] = _angles_for_phase(data[key]["Stations"], num_phase)
            angles2[:, 0, :] = _angles_for_phase(data[key]["Stations"], den_phase)
            angles1 = np.asarray(angles1, dtype=float)
            angles2 = np.asarray(angles2, dtype=float)
            angles = [angles1, angles2]
            _measured = np.asarray(data[key]["Measured"], dtype=float)
            error = np.asarray(data[key]["Error"], dtype=float)
            meta_names = np.asarray(data[key]["Stations"]["Name"], dtype=object).reshape(-1)
            meta_az = np.asarray(data[key]["Stations"]["Azimuth"], dtype=float).reshape(-1)
            meta_to = np.asarray(data[key]["Stations"]["TakeOffAngle"], dtype=float).reshape(-1)

        # Normalise measurement shapes:
        # - Standard case: _measured has two columns (numerator, denominator).
        # - Some data (e.g. Krafla SH/SVAmplitudeRatio) provide a single
        #   column which is already the ratio; in that case we treat the
        #   denominator amplitude as 1.0 and reuse the two error columns.
        if _measured.ndim == 1:
            _measured = _measured.reshape(-1, 1)
        if error.ndim == 1:
            error = error.reshape(-1, 1)

        if _measured.shape[1] >= 2:
            num_meas = _measured[:, 0]
            den_meas = _measured[:, 1]
            err_num = error[:, 0] if error.shape[1] >= 1 else error[:, 0]
            err_den = error[:, 1] if error.shape[1] >= 2 else error[:, 0]
        else:
            # Single-column "Measured" interpreted as a precomputed ratio.
            # Assume a notional denominator amplitude of 1.0 and reuse the
            # two error columns for numerator/denominator uncertainties.
            num_meas = _measured[:, 0]
            den_meas = np.ones_like(num_meas)
            err_num = error[:, 0] if error.shape[1] >= 1 else error[:, 0]
            err_den = error[:, 1] if error.shape[1] >= 2 else error[:, 0]

        this_amp_ratio = np.abs(num_meas / den_meas).astype(float)
        this_perc_err1 = (err_num / np.abs(num_meas)).astype(float)
        this_perc_err2 = (err_den / np.abs(den_meas)).astype(float)
        if return_metadata:
            n_obs = this_amp_ratio.shape[0]
            if meta_names.shape[0] != n_obs or meta_az.shape[0] != n_obs or meta_to.shape[0] != n_obs:
                raise ValueError(
                    f"Amplitude-ratio metadata length mismatch for {key}: "
                    f"observations={n_obs}, names={meta_names.shape[0]}, "
                    f"azimuth={meta_az.shape[0]}, takeoff={meta_to.shape[0]}"
                )
            metadata_parts["station_names"].append(meta_names)
            metadata_parts["azimuth"].append(meta_az)
            metadata_parts["takeoff"].append(meta_to)
            metadata_parts["ratio_key"].append(np.full(n_obs, key, dtype=object))

        if not a:
            a = True
            a1 = angles[0]
            a2 = angles[1]
            amplitude_ratio = this_amp_ratio
            percentage_error1 = this_perc_err1
            percentage_error2 = this_perc_err2
        else:
            a1 = np.append(a1, angles[0], axis=0)
            a2 = np.append(a2, angles[1], axis=0)
            amplitude_ratio = np.append(amplitude_ratio, this_amp_ratio, axis=0)
            percentage_error1 = np.append(percentage_error1, this_perc_err1, axis=0)
            percentage_error2 = np.append(percentage_error2, this_perc_err2, axis=0)

    if return_metadata:
        metadata = {
            name: np.concatenate(parts, axis=0) if parts else np.asarray([], dtype=object)
            for name, parts in metadata_parts.items()
        }
        metadata["azimuth"] = metadata["azimuth"].astype(float, copy=False)
        metadata["takeoff"] = metadata["takeoff"].astype(float, copy=False)
        return a1, a2, amplitude_ratio, percentage_error1, percentage_error2, metadata

    return a1, a2, amplitude_ratio, percentage_error1, percentage_error2
