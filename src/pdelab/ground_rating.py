"""Steady rating headroom from the measured Potsdam ground temperature.

Temperature-only comparison for practising engineers: the 100 cm measured
soil temperature is used as the undisturbed ground temperature at burial
depth, and the resulting steady allowable current is compared with a rating
that uses one fixed summer ground temperature.  Soil moisture is not
measured here, so soil resistivity is varied as a sensitivity.  This is a
teaching calculation on an illustrative cable, not a rating method for real
installations.  No plotting or file access is done here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import cable
from .cable_transient import ILLUSTRATIVE_CABLE, analytic_internal_resistance


def total_resistance_for_resistivity(
    soil_resistivity_k_m_per_w: float,
) -> float:
    """Illustrative total resistance with a changed soil resistivity."""
    data = ILLUSTRATIVE_CABLE
    internal = analytic_internal_resistance()["total_internal_k_m_per_w"]
    external_at_one = cable.bipolar_thermal_resistance(
        1.0,
        float(data["depth_m"]),
        float(2.0 * data["sheath_outer_radius_m"]),
    )
    return float(internal + float(soil_resistivity_k_m_per_w) * external_at_one)


def conductor_resistance_at(temperature_c: float) -> float:
    data = ILLUSTRATIVE_CABLE
    return float(
        data["conductor_r20_ohm_per_m"]
        * (1.0 + data["conductor_alpha_per_k"] * (temperature_c - 20.0))
    )


def allowable_current(
    ground_temperature_c: np.ndarray | float,
    total_resistance_k_m_per_w: float,
    *,
    max_conductor_temperature_c: float | None = None,
) -> np.ndarray:
    """Steady current at the maximum conductor temperature."""
    data = ILLUSTRATIVE_CABLE
    t_max = float(
        data["maximum_conductor_temperature_c"]
        if max_conductor_temperature_c is None
        else max_conductor_temperature_c
    )
    r_limit = conductor_resistance_at(t_max)
    rise = t_max - np.asarray(ground_temperature_c, dtype=float)
    if np.any(rise <= 0.0):
        raise ValueError("ground temperature must stay below the conductor limit")
    return np.sqrt(rise / (r_limit * float(total_resistance_k_m_per_w)))


def headroom_summary(
    hourly_allowable_a: np.ndarray,
    fixed_allowable_a: float,
    *,
    hours_per_step: float = 1.0,
) -> dict[str, Any]:
    """Current and I-squared gains relative to a fixed-temperature rating.

    Heating scales as current squared, so the integral of
    ``(I_allow(t)^2 - I_fixed^2)`` is the mean gain in permissible heat;
    the current gain is the ratio of the mean allowable current.
    """
    i = np.asarray(hourly_allowable_a, dtype=float)
    finite = np.isfinite(i)
    i = i[finite]
    delta_i2 = i ** 2 - fixed_allowable_a ** 2
    total_fixed_i2_hours = fixed_allowable_a ** 2 * i.size * hours_per_step
    headroom_i2_hours = float(np.sum(delta_i2) * hours_per_step)
    mean_allowable = float(np.mean(i))
    return {
        "n_hours": int(i.size),
        "mean_allowable_a": mean_allowable,
        "min_allowable_a": float(np.min(i)),
        "max_allowable_a": float(np.max(i)),
        "fixed_allowable_a": float(fixed_allowable_a),
        "mean_gain_current_percent": float(
            100.0 * (mean_allowable / float(fixed_allowable_a) - 1.0)
        ),
        "headroom_a2_h": headroom_i2_hours,
        "fixed_a2_h": float(total_fixed_i2_hours),
        "headroom_percent_of_fixed": float(
            100.0 * headroom_i2_hours / total_fixed_i2_hours
        ),
        "non_conservative_hours": int(np.sum(i < fixed_allowable_a)),
        "non_conservative_percent": float(
            100.0 * np.mean(i < fixed_allowable_a)
        ),
    }


def fixed_temperature_comparison(
    ground_temperature_c: np.ndarray,
    fixed_temperature_c: float,
    total_resistance_k_m_per_w: float,
) -> dict[str, Any]:
    """Compare a fixed ground temperature with the measured ground record."""
    ground = np.asarray(ground_temperature_c, dtype=float)
    fixed_rating = float(
        allowable_current(float(fixed_temperature_c),
                          float(total_resistance_k_m_per_w))
    )
    hourly = allowable_current(ground, float(total_resistance_k_m_per_w))
    summary = headroom_summary(hourly, fixed_rating)
    return {
        "fixed_temperature_c": float(fixed_temperature_c),
        "fixed_allowable_a": fixed_rating,
        **summary,
    }


def monthly_summary(
    ground_temperature_c: np.ndarray,
    month: np.ndarray,
    allowable_a: np.ndarray,
    fixed_allowable_a: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in range(1, 13):
        sel = (month == m) & np.isfinite(ground_temperature_c) & np.isfinite(allowable_a)
        t = np.asarray(ground_temperature_c)[sel]
        i = np.asarray(allowable_a)[sel]
        if t.size == 0:
            rows.append({"month": m, "n_hours": 0})
            continue
        rows.append({
            "month": m,
            "n_hours": int(t.size),
            "ground_mean_c": float(np.mean(t)),
            "ground_min_c": float(np.min(t)),
            "ground_max_c": float(np.max(t)),
            "allowable_mean_a": float(np.mean(i)),
            "allowable_median_a": float(np.median(i)),
            "allowable_min_a": float(np.min(i)),
            "allowable_max_a": float(np.max(i)),
            "non_conservative_hours": int(np.sum(i < fixed_allowable_a)),
        })
    return rows


def daily_summary(
    ground_temperature_c: np.ndarray,
    year: np.ndarray,
    day_of_year: np.ndarray,
    total_resistance_k_m_per_w: float,
) -> dict[str, Any]:
    """Daily mean ground temperature and the resulting daily allowable current."""
    t = np.asarray(ground_temperature_c, dtype=float)
    keys: dict[tuple[int, int], list[float]] = {}
    for ti, yi, di in zip(t, year, day_of_year):
        if np.isfinite(ti):
            keys.setdefault((int(yi), int(di)), []).append(float(ti))
    means = np.array([np.mean(values) for values in keys.values()], dtype=float)
    daily_current = allowable_current(means, total_resistance_k_m_per_w)
    return {
        "n_days": int(len(means)),
        "daily_ground_mean_c": means,
        "daily_allowable_a": daily_current,
        "mean_daily_allowable_a": float(np.mean(daily_current)),
        "min_daily_allowable_a": float(np.min(daily_current)),
        "max_daily_allowable_a": float(np.max(daily_current)),
    }
