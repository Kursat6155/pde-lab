"""One-dimensional heat conduction in real ground driven by measured soil temperature.

The module fits a single thermal diffusivity to the DWD Potsdam soil
temperature series at 5 cm depth and checks the resulting model at 20, 50
and 100 cm.  There is no plotting or file access here; :mod:`pdelab.data`
loads the packaged file.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.sparse.linalg import splu

from . import elliptic

POTSDAM_DEPTHS_M = {
    "t005_c": 0.05,
    "t010_c": 0.10,
    "t020_c": 0.20,
    "t050_c": 0.50,
    "t100_c": 1.00,
}
MODEL_DEPTHS_M = (0.20, 0.50, 1.00)
SPINUP_YEARS = (2012, 2013, 2014)
FIT_YEAR = 2015
TEST_YEARS = tuple(range(2016, 2026))


def regularise_potsdam(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Put a raw Potsdam record on a complete hourly time axis.

    Missing rows are inserted and empty values become ``nan``.  The measured
    5 cm driver is linearly interpolated over its short gaps so that every
    model step has a surface value; the other depths keep ``nan`` where no
    measurement exists and are ignored by all metrics.
    """
    time = np.asarray(data["time"], dtype="datetime64[m]")
    if len(time) < 2:
        raise ValueError("need at least two time stamps")
    full = np.arange(time[0], time[-1] + np.timedelta64(1, "h"),
                     np.timedelta64(1, "h"))
    out: dict[str, np.ndarray] = {"time": full}
    out["year"] = full.astype("datetime64[Y]").astype(int) + 1970
    out["month"] = (
        full.astype("datetime64[M]").astype(int)
        - full.astype("datetime64[Y]").astype(int) * 12 + 1
    )
    out["day_of_year"] = (
        full.astype("datetime64[D]") - full.astype("datetime64[Y]")
    ).astype("timedelta64[D]").astype(int) + 1
    idx = np.searchsorted(full, time)
    if np.any(idx >= len(full)) or np.any(full[idx] != time):
        raise ValueError("time stamps are not aligned to whole hours")
    for name in ("t005_c", "t010_c", "t020_c", "t050_c", "t100_c"):
        arr = np.full(len(full), np.nan, dtype=float)
        arr[idx] = np.asarray(data[name], dtype=float)
        if name == "t005_c":
            finite = np.isfinite(arr)
            if finite.sum() < 2:
                raise ValueError("5 cm temperature has too few values")
            arr = np.interp(np.arange(len(arr)), np.flatnonzero(finite),
                            arr[finite])
        out[name] = arr
    out["inserted_rows"] = np.array(
        [int(len(full) - len(time))], dtype=int
    )
    return out


def soil_grid(
    *,
    top_depth: float = 0.05,
    bottom_depth: float = 10.0,
    dx_fine: float = 0.01,
    fine_zone: float = 1.5,
    growth: float = 1.16,
) -> np.ndarray:
    """Return stretched cell faces from 5 cm down to ``bottom_depth``.

    The first ``fine_zone`` metres below the top face use uniform cells of
    size ``dx_fine``.  Below that the cell size grows geometrically up to the
    insulated bottom face.
    """
    if top_depth < 0 or bottom_depth <= top_depth or dx_fine <= 0:
        raise ValueError("invalid soil grid parameters")
    if growth <= 1.0:
        raise ValueError("growth must be > 1")
    fine_stop = min(bottom_depth, top_depth + fine_zone)
    points: list[float] = []
    x = top_depth
    while x < fine_stop - 1e-12:
        points.append(x)
        x += dx_fine
    if not points:
        points.append(top_depth)
    x = points[-1] + dx_fine if fine_stop <= bottom_depth else points[-1]
    if x < bottom_depth - 1e-12:
        points.append(x)
    step = dx_fine
    while x < bottom_depth - 1e-12:
        step *= growth
        x = min(bottom_depth, x + step)
        if x > bottom_depth - 1e-9:
            x = bottom_depth
        points.append(x)
    faces = np.array(sorted(set(round(v, 12) for v in points)), dtype=float)
    faces[0] = top_depth
    faces[-1] = bottom_depth
    if len(faces) < 2 or np.any(np.diff(faces) <= 0):
        raise ValueError("soil grid construction failed")
    return faces


def _depth_weights(faces: np.ndarray, depths: tuple[float, ...]):
    centers = 0.5 * (faces[:-1] + faces[1:])
    weights = []
    for depth in depths:
        if depth < centers[0] or depth > centers[-1]:
            raise ValueError(f"depth {depth} outside the soil grid")
        i = int(np.clip(np.searchsorted(centers, depth) - 1, 0,
                        len(centers) - 2))
        t = (depth - centers[i]) / (centers[i + 1] - centers[i])
        weights.append((i, 1.0 - t, i + 1, t))
    return weights


def simulate_soil_temperature(
    surface_c: np.ndarray,
    alpha: float,
    *,
    dt_hours: float = 1.0,
    bottom_depth: float = 10.0,
    dx_fine: float = 0.01,
    fine_zone: float = 1.5,
    initial_c: float | None = None,
    eval_depths: tuple[float, ...] = MODEL_DEPTHS_M,
    grid_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve the 1D heat equation below the measured 5 cm temperature.

    The top Dirichlet face is at ``0.05 m`` with value ``surface_c``; the
    bottom face is insulated.  Crank-Nicolson is used with the theta-scheme
    operator from :mod:`pdelab.elliptic` and a constant time step.  Returns
    the cell-face grid and the interpolated temperatures at ``eval_depths``.
    """
    surface = np.asarray(surface_c, dtype=float)
    if surface.ndim != 1 or len(surface) < 2:
        raise ValueError("surface_c must be a 1D series with at least two points")
    if not np.all(np.isfinite(surface)):
        raise ValueError("surface_c must be finite")
    if alpha <= 0 or dt_hours <= 0:
        raise ValueError("alpha and dt_hours must be positive")
    if grid_faces is None:
        faces = soil_grid(
            top_depth=0.05, bottom_depth=bottom_depth,
            dx_fine=dx_fine, fine_zone=fine_zone,
        )
    else:
        faces = np.asarray(grid_faces, dtype=float)
    if faces[0] != 0.05:
        raise ValueError("the 5 cm boundary must sit at the first face")
    if eval_depths and (np.min(eval_depths) <= faces[0] or
                        np.max(eval_depths) >= faces[-1]):
        raise ValueError("evaluation depth outside the domain")
    depths = tuple(float(v) for v in eval_depths)
    weights = _depth_weights(faces, depths) if depths else []
    system = elliptic.build_cartesian_system_1d(
        faces, alpha, 0.0, {"left": ("dirichlet", 0.0)}
    )
    mass = np.diff(faces)
    dt = dt_hours * 3600.0
    m_diag = sparse.diags(mass)
    lhs = (m_diag / dt + 0.5 * system.matrix).tocsc()
    lu = splu(lhs)
    rhs_matrix = m_diag / dt - 0.5 * system.matrix
    term = next(t for t in system.boundary_terms if t["side"] == "left")
    coeff = float(np.asarray(term["coeff"]).ravel()[0])
    n_cells = len(mass)
    if initial_c is None:
        initial_c = float(np.mean(surface[:min(len(surface), 26304)]))
    u = np.full(n_cells, float(initial_c), dtype=float)
    history = np.empty((len(surface), len(depths)), dtype=float)

    def record(k: int) -> None:
        for j, (i0, w0, i1, w1) in enumerate(weights):
            history[k, j] = w0 * u[i0] + w1 * u[i1]

    if depths:
        record(0)
    scaled = 0.5 * coeff
    for k in range(len(surface) - 1):
        rhs = rhs_matrix @ u
        rhs[0] += scaled * (surface[k] + surface[k + 1])
        u = lu.solve(rhs)
        if depths:
            record(k + 1)
    return {
        "faces": faces,
        "centers": 0.5 * (faces[:-1] + faces[1:]),
        "temperature_c": history,
        "depths_m": np.array(depths, dtype=float),
        "n_cells": int(n_cells),
        "n_steps": int(len(surface) - 1),
        "dt_hours": float(dt_hours),
        "bottom_depth_m": float(faces[-1]),
        "alpha": float(alpha),
    }


def subset_time(data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return a copy of a regularised data record restricted to a boolean mask."""
    out: dict[str, np.ndarray] = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.shape == mask.shape:
            out[key] = value[mask]
        else:
            out[key] = value
    return out


def fit_soil_diffusivity(
    surface_c: np.ndarray,
    measured_depth_c: np.ndarray,
    fit_mask: np.ndarray,
    *,
    depth: float = 1.0,
    bottom_depth: float = 15.0,
    dx_fine: float = 0.01,
    fine_zone: float = 1.5,
    alpha_bounds: tuple[float, float] = (5.0e-8, 2.0e-6),
    xatol: float = 2.0e-4,
) -> dict[str, Any]:
    """Fit thermal diffusivity continuously to 100 cm MAE on one year."""
    surface = np.asarray(surface_c, dtype=float)
    target = np.asarray(measured_depth_c, dtype=float)
    mask = np.asarray(fit_mask, dtype=bool) & np.isfinite(target)
    if mask.sum() < 24:
        raise ValueError("not enough finite target values for a fit")
    faces = soil_grid(
        top_depth=0.05, bottom_depth=bottom_depth, dx_fine=dx_fine,
        fine_zone=fine_zone,
    )
    initial_c = float(np.mean(surface[:min(len(surface), 26304)]))
    cache: dict[str, Any] = {"calls": 0}

    def objective(log10_alpha: float) -> float:
        cache["calls"] += 1
        alpha = 10.0 ** float(log10_alpha)
        result = simulate_soil_temperature(
            surface, alpha, grid_faces=faces, eval_depths=(depth,),
            initial_c=initial_c,
        )
        model = result["temperature_c"][:, 0]
        err = model[mask] - target[mask]
        return float(np.mean(np.abs(err)))

    opt = minimize_scalar(
        objective,
        bounds=(float(np.log10(alpha_bounds[0])),
                float(np.log10(alpha_bounds[1]))),
        method="bounded",
        options={"xatol": xatol},
    )
    alpha_fit = float(10.0 ** opt.x)
    return {
        "alpha_m2_per_s": alpha_fit,
        "mae_c": float(opt.fun),
        "nfev": int(cache["calls"]),
        "alpha_bounds_m2_per_s": [float(alpha_bounds[0]),
                                  float(alpha_bounds[1])],
        "xatol_log10": float(xatol),
        "success": bool(opt.success),
        "message": str(opt.message),
        "n_fit_rows": int(mask.sum()),
        "fit_year": FIT_YEAR,
        "objective_depth_m": float(depth),
    }


def day_of_year_baseline(
    data: dict[str, np.ndarray],
    depth_key: str,
    train_year: int,
    n_days: int = 366,
) -> dict[str, Any]:
    """Day-of-year mean climatology from the training period."""
    train = np.isin(data["year"], [train_year, train_year + 1,
                                   train_year + 2, train_year + 3])
    values = np.asarray(data[depth_key], dtype=float)
    doy = np.asarray(data["day_of_year"], dtype=int)
    means = np.full(n_days, np.nan)
    for day in range(1, n_days + 1):
        sel = train & (doy == day) & np.isfinite(values)
        if np.any(sel):
            means[day - 1] = float(np.mean(values[sel]))
    finite = np.isfinite(means)
    if not np.all(finite):
        means = np.interp(np.arange(n_days), np.flatnonzero(finite),
                          means[finite])
    return {"doy_mean_c": means}


def annual_harmonic_fit(
    time_days: np.ndarray,
    values: np.ndarray,
) -> dict[str, Any]:
    """Least-squares fit of ``c + a cos(w t) + b sin(w t)``."""
    t = np.asarray(time_days, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y)
    omega = 2.0 * np.pi / 365.25
    design = np.column_stack([
        np.ones(mask.sum()), np.cos(omega * t[mask]),
        np.sin(omega * t[mask]),
    ])
    coeff, *_ = np.linalg.lstsq(design, y[mask], rcond=None)
    amplitude = float(np.hypot(coeff[1], coeff[2]))
    phase = float(np.arctan2(coeff[2], coeff[1]))
    return {
        "mean_c": float(coeff[0]),
        "cos_coefficient_c": float(coeff[1]),
        "sin_coefficient_c": float(coeff[2]),
        "amplitude_c": amplitude,
        "phase_rad": phase,
        "omega_rad_per_day": float(omega),
        "n_rows": int(mask.sum()),
    }


def predict_annual_harmonic(
    time_days: np.ndarray, fit: dict[str, Any]
) -> np.ndarray:
    t = np.asarray(time_days, dtype=float)
    omega = fit["omega_rad_per_day"]
    return (
        fit["mean_c"]
        + fit["cos_coefficient_c"] * np.cos(omega * t)
        + fit["sin_coefficient_c"] * np.sin(omega * t)
    )


def exponential_running_mean(series: np.ndarray, tau_hours: float) -> np.ndarray:
    """Causal exponential running mean of a finite hourly series."""
    x = np.asarray(series, dtype=float)
    tau = float(tau_hours)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("series must be a finite one-dimensional array")
    if tau <= 0:
        raise ValueError("tau_hours must be positive")
    alpha = 1.0 - float(np.exp(-1.0 / tau))
    filtered, _ = lfilter(
        [alpha], [1.0, -(1.0 - alpha)], x,
        zi=[(1.0 - alpha) * x[0]],
    )
    return filtered


def fit_exponential_running_mean_baseline(
    surface_c: np.ndarray,
    target_c: np.ndarray,
    train_mask: np.ndarray,
    *,
    tau_bounds_hours: tuple[float, float] = (0.25, 24.0 * 200.0),
    xatol: float = 0.005,
) -> dict[str, Any]:
    """Fit an exponential running mean of 5 cm plus a linear map per depth.

    The time constant and the linear map are fitted on ``train_mask`` only,
    by minimising the training MAE.  This baseline sees the same measured
    5 cm input as the heat-equation model, but at each depth it has its own
    time constant, offset and gain.
    """
    surface = np.asarray(surface_c, dtype=float)
    target = np.asarray(target_c, dtype=float)
    train = np.asarray(train_mask, dtype=bool) & np.isfinite(target)
    if train.sum() < 24:
        raise ValueError("not enough finite target values for a fit")
    low, high = tau_bounds_hours
    if low <= 0 or high <= low:
        raise ValueError("invalid time-constant bounds")
    y_train = target[train]
    y_mean = float(np.mean(y_train))
    cache: dict[str, Any] = {"calls": 0}

    def coefficients(tau_hours: float) -> tuple[float, float, np.ndarray]:
        em = exponential_running_mean(surface, tau_hours)
        x_train = em[train]
        x_mean = float(np.mean(x_train))
        x_var = float(np.var(x_train))
        gain = (float(np.mean((x_train - x_mean) * (y_train - y_mean)))
                / x_var) if x_var > 0 else 0.0
        offset = y_mean - gain * x_mean
        return offset, gain, em

    def objective(log10_tau: float) -> float:
        cache["calls"] += 1
        offset, gain, em = coefficients(10.0 ** float(log10_tau))
        return float(np.mean(np.abs(offset + gain * em[train] - y_train)))

    opt = minimize_scalar(
        objective,
        bounds=(float(np.log10(low)), float(np.log10(high))),
        method="bounded",
        options={"xatol": float(xatol)},
    )
    tau_hours = float(10.0 ** opt.x)
    offset, gain, em = coefficients(tau_hours)
    prediction = offset + gain * em
    return {
        "tau_hours": tau_hours,
        "tau_days": tau_hours / 24.0,
        "offset_c": float(offset),
        "gain": float(gain),
        "train_mae_c": float(np.mean(np.abs(prediction[train] - y_train))),
        "nfev": int(cache["calls"]),
        "n_train": int(train.sum()),
        "tau_bounds_hours": [float(low), float(high)],
        "time_series_c": prediction,
    }


def annual_wave_diffusivity(
    data: dict[str, np.ndarray],
    *,
    train_years: tuple[int, ...] = (2012, 2013, 2014, 2015),
    shallow_key: str = "t005_c",
    deep_key: str = "t100_c",
) -> dict[str, Any]:
    """Estimate diffusivity from annual amplitude ratio and phase lag."""
    train = np.isin(data["year"], list(train_years))
    time = np.asarray(data["time"], dtype="datetime64[m]")
    days = (time - time[0]).astype("timedelta64[m]").astype(float) / 1440.0
    shallow = annual_harmonic_fit(days[train], data[shallow_key][train])
    deep = annual_harmonic_fit(days[train], data[deep_key][train])
    delta_z = POTSDAM_DEPTHS_M[deep_key] - POTSDAM_DEPTHS_M[shallow_key]
    if delta_z <= 0:
        raise ValueError("deep_key must be deeper than shallow_key")
    omega = shallow["omega_rad_per_day"] / 86400.0
    ratio = shallow["amplitude_c"] / deep["amplitude_c"]
    if ratio <= 1.0:
        raise ValueError("annual amplitude does not decay with depth")
    alpha_amplitude = 0.5 * omega * (delta_z / np.log(ratio)) ** 2
    phase_difference = deep["phase_rad"] - shallow["phase_rad"]
    phase_difference = float((phase_difference + np.pi) % (2.0 * np.pi) - np.pi)
    if phase_difference <= 0.0:
        raise ValueError("deep phase does not lag the shallow phase")
    alpha_phase = 0.5 * omega * (delta_z / phase_difference) ** 2
    return {
        "train_years": [int(y) for y in train_years],
        "shallow_key": shallow_key,
        "deep_key": deep_key,
        "delta_z_m": float(delta_z),
        "omega_rad_per_s": float(omega),
        "shallow_fit": shallow,
        "deep_fit": deep,
        "amplitude_ratio_shallow_over_deep": float(ratio),
        "phase_lag_rad": float(phase_difference),
        "alpha_from_amplitude_m2_per_s": float(alpha_amplitude),
        "alpha_from_phase_m2_per_s": float(alpha_phase),
    }


def metrics_against_measured(
    model_c: np.ndarray, measured_c: np.ndarray
) -> dict[str, float | int]:
    err = np.asarray(model_c, dtype=float) - np.asarray(measured_c, dtype=float)
    finite = np.isfinite(err)
    if not np.any(finite):
        return {"n": 0, "mae_k": float("nan"), "bias_k": float("nan"),
                "max_abs_k": float("nan"), "rmse_k": float("nan")}
    e = err[finite]
    return {
        "n": int(e.size),
        "mae_k": float(np.mean(np.abs(e))),
        "bias_k": float(np.mean(e)),
        "max_abs_k": float(np.max(np.abs(e))),
        "rmse_k": float(np.sqrt(np.mean(e ** 2))),
    }
