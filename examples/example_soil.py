"""Potsdam soil temperature: diffusivity fit, backtest and baselines."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from pdelab import data, soil

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

DEPTH_KEYS = ("t020_c", "t050_c", "t100_c")
DEPTH_LABELS = ("20 cm", "50 cm", "100 cm")


def _metrics(model, measured):
    return soil.metrics_against_measured(model, measured)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    raw = data.load_potsdam_soil_temperature()
    reg = soil.regularise_potsdam(raw)
    years = reg["year"]
    time = reg["time"]
    days = (time - time[0]).astype("timedelta64[m]").astype(float) / 1440.0
    train_mask = years <= soil.FIT_YEAR
    surface_train = reg["t005_c"][train_mask]
    measured_train_100 = reg["t100_c"][train_mask]
    fit_local_mask = (years[train_mask] == soil.FIT_YEAR) & np.isfinite(
        measured_train_100
    )

    fit = soil.fit_soil_diffusivity(
        surface_train, measured_train_100, fit_local_mask, xatol=2.0e-4,
    )
    alpha = fit["alpha_m2_per_s"]
    spin_initial = float(np.mean(reg["t005_c"][years <= 2014]))

    full = soil.simulate_soil_temperature(
        reg["t005_c"], alpha, bottom_depth=15.0,
        initial_c=spin_initial, eval_depths=soil.MODEL_DEPTHS_M,
    )
    model = full["temperature_c"]
    test_mask = years >= 2016

    # Per-year and overall unseen metrics.
    per_year = []
    for year in soil.TEST_YEARS:
        sel = years == year
        row = {"year": int(year)}
        for j, key in enumerate(DEPTH_KEYS):
            row[key] = _metrics(model[sel, j], reg[key][sel])
        per_year.append(row)
    overall = {}
    for j, key in enumerate(DEPTH_KEYS):
        overall[key] = _metrics(model[test_mask, j], reg[key][test_mask])

    # Monthly error statistics on the unseen years.
    month = reg["month"]
    monthly_error = {}
    for j, key in enumerate(DEPTH_KEYS):
        rows = []
        for m in range(1, 13):
            sel = test_mask & (month == m) & np.isfinite(reg[key])
            err = model[sel, j] - reg[key][sel]
            rows.append({
                "month": m,
                "mean_error_k": float(np.mean(err)),
                "mae_k": float(np.mean(np.abs(err))),
                "max_abs_k": float(np.max(np.abs(err))),
                "n_hours": int(err.size),
            })
        monthly_error[key] = rows

    # Baselines fitted on 2012-2015 only: calendar baselines, then the same
    # measured 5 cm input through an exponential running mean per depth.
    doy = reg["day_of_year"]
    baselines = {}
    doy_predictions = {}
    harmonic_predictions = {}
    ema_predictions = {}
    for j, key in enumerate(DEPTH_KEYS):
        doy_fit = soil.day_of_year_baseline(reg, key, 2012)
        doy_pred = doy_fit["doy_mean_c"][doy - 1]
        doy_predictions[key] = doy_pred
        harmonic_fit = soil.annual_harmonic_fit(
            days[years <= 2015], reg[key][years <= 2015]
        )
        harmonic_pred = soil.predict_annual_harmonic(days, harmonic_fit)
        harmonic_predictions[key] = harmonic_pred
        ema_fit = soil.fit_exponential_running_mean_baseline(
            reg["t005_c"], reg[key], train_mask,
        )
        ema_pred = ema_fit.pop("time_series_c")
        ema_predictions[key] = ema_pred
        model_test = _metrics(model[test_mask, j], reg[key][test_mask])
        for name, pred in (("day_of_year_mean", doy_pred),
                           ("annual_harmonic", harmonic_pred),
                           ("exponential_running_mean", ema_pred)):
            base_test = _metrics(pred[test_mask], reg[key][test_mask])
            extra = {}
            if name == "exponential_running_mean":
                extra = {k: ema_fit[k] for k in (
                    "tau_hours", "tau_days", "offset_c", "gain", "train_mae_c",
                    "nfev", "n_train",
                )}
            baselines.setdefault(name, {})[key] = {
                **base_test,
                **extra,
                "skill_vs_model_mae": float(
                    1.0 - model_test["mae_k"] / base_test["mae_k"]
                ),
                "skill_vs_model_rmse": float(
                    1.0 - model_test["rmse_k"] / base_test["rmse_k"]
                ),
            }
        baselines.setdefault("harmonic_fits", {})[key] = harmonic_fit

    # Time-step check: halve the Crank-Nicolson time step to 0.5 h.
    n_hours = len(reg["t005_c"])
    half_time = np.arange(2 * n_hours - 1, dtype=float) / 2.0
    surface_half = np.interp(
        half_time, np.arange(n_hours, dtype=float), reg["t005_c"]
    )
    half = soil.simulate_soil_temperature(
        surface_half, alpha, dt_hours=0.5, bottom_depth=15.0,
        initial_c=spin_initial, eval_depths=soil.MODEL_DEPTHS_M,
    )["temperature_c"][::2]
    time_step_difference = half[test_mask] - model[test_mask]
    time_step_check = {
        "reference_dt_hours": 1.0,
        "finer_dt_hours": 0.5,
        "max_abs_difference_k": [
            float(v) for v in np.max(np.abs(time_step_difference), axis=0)
        ],
        "mae_difference_k": [
            float(v) for v in np.mean(np.abs(time_step_difference), axis=0)
        ],
        "depths": list(DEPTH_LABELS),
    }

    # The bottom boundary must not matter: compare 10, 15 and 20 m.
    bottom_fields = {}
    for bottom in (10.0, 15.0, 20.0):
        bottom_fields[bottom] = soil.simulate_soil_temperature(
            reg["t005_c"], alpha, bottom_depth=bottom,
            initial_c=spin_initial, eval_depths=soil.MODEL_DEPTHS_M,
        )["temperature_c"]
    bottom_check = {
        "bottom_depths_m": [10.0, 15.0, 20.0],
        "reference_depth_m": 15.0,
        "max_abs_difference_k": {
            "10_vs_15": [float(v) for v in np.max(
                np.abs(bottom_fields[10.0][test_mask] -
                       bottom_fields[15.0][test_mask]), axis=0
            )],
            "20_vs_15": [float(v) for v in np.max(
                np.abs(bottom_fields[20.0][test_mask] -
                       bottom_fields[15.0][test_mask]), axis=0
            )],
        },
        "test_mask_years": list(soil.TEST_YEARS),
    }

    # One-hour relative shift between the 5 cm driver and the deeper targets.
    shifts = {}
    for shift in (-1, 0, 1):
        if shift == 0:
            surface_shifted = reg["t005_c"]
        else:
            surface_shifted = np.empty_like(reg["t005_c"])
            if shift > 0:
                surface_shifted[:shift] = reg["t005_c"][0]
                surface_shifted[shift:] = reg["t005_c"][:-shift]
            else:
                surface_shifted[shift:] = reg["t005_c"][-1]
                surface_shifted[:shift] = reg["t005_c"][-shift:]
        if shift == 0:
            field = model
        else:
            field = soil.simulate_soil_temperature(
                surface_shifted, alpha, bottom_depth=15.0,
                initial_c=spin_initial, eval_depths=soil.MODEL_DEPTHS_M,
            )["temperature_c"]
        shifts[str(shift)] = {
            key: _metrics(field[test_mask, j], reg[key][test_mask])
            for j, key in enumerate(DEPTH_KEYS)
        }

    wave = soil.annual_wave_diffusivity(reg)
    wave["fitted_alpha_m2_per_s"] = alpha
    wave["relative_difference_amplitude"] = float(
        (wave["alpha_from_amplitude_m2_per_s"] - alpha) / alpha
    )
    wave["relative_difference_phase"] = float(
        (wave["alpha_from_phase_m2_per_s"] - alpha) / alpha
    )

    results = {
        "data": {
            "station": "DWD 3987 Potsdam",
            "raw_rows": int(len(raw["time"])),
            "regular_hours": int(len(reg["time"])),
            "inserted_rows": int(reg["inserted_rows"][0]),
            "start": str(time[0]),
            "end": str(time[-1]),
            "depths_m": soil.POTSDAM_DEPTHS_M,
            "missing_raw": {
                key: int(count)
                for key, count in zip(data.POTSDAM_COLUMNS, raw["missing"])
            },
            "timestamp_note": (
                "All depths share one timestamp convention, so a common "
                "shift cancels.  The DWD description gives YYYYMMDDHH24 in "
                "UTC but does not settle from the files whether the stamp is "
                "the start or end of the hour; shifting only the 5 cm driver "
                "relative to the deeper series tests that the series are "
                "aligned with each other."
            ),
        },
        "grid": {
            "n_cells": full["n_cells"],
            "bottom_depth_m": full["bottom_depth_m"],
            "dt_hours": full["dt_hours"],
            "dx_fine_m": 0.01,
        },
        "fit": fit,
        "unseen_overall": overall,
        "unseen_per_year": per_year,
        "monthly_error": monthly_error,
        "baselines": baselines,
        "bottom_check": bottom_check,
        "time_step_check": time_step_check,
        "timestamp_shift": shifts,
        "annual_wave": wave,
        "interpretation": {
            "bias_note": (
                "The model is slightly warm at all three depths on the unseen "
                "years; seasonal moisture, freezing and the sensor record are "
                "candidate causes that these data do not separate."
            ),
            "note": (
                "The 5 cm measured temperature is the only driver; the 20, 50 "
                "and 100 cm temperatures are never used to force the model."
            ),
        },
    }
    (RESULTS / "soil_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    # Daily means for the figure on actual dates.
    dates = time.astype("datetime64[D]")
    test_dates = dates[test_mask]
    unique_dates = np.unique(test_dates)
    daily = {}
    for key, depth_index in zip(DEPTH_KEYS, range(3)):
        measured_daily = np.full(len(unique_dates), np.nan)
        model_daily = np.full(len(unique_dates), np.nan)
        for idx, date in enumerate(unique_dates):
            sel = test_mask & (dates == date)
            if np.sum(sel) < 12:
                continue
            if np.any(np.isfinite(reg[key][sel])):
                measured_daily[idx] = float(np.nanmean(reg[key][sel]))
            model_daily[idx] = float(np.mean(model[sel, depth_index]))
        daily[key] = (measured_daily, model_daily)
    date_axis = unique_dates.astype("datetime64[s]").astype(object)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))
    ax = axes[0]
    meas_100, model_100 = daily["t100_c"]
    ax.plot(date_axis, meas_100, lw=0.7, color="#0072B2",
            label="measured 100 cm")
    ax.plot(date_axis, model_100, lw=0.7, color="#D55E00", alpha=0.8,
            label="model 100 cm")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Temperature (°C)", fontsize=12)
    ax.set_title("Potsdam 100 cm, 2016-2025 unseen", fontsize=12)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=10)

    # One year closely: 2018 at all three depths.
    ax = axes[1]
    zoom_start = np.datetime64("2018-01-01T00:00", "s").astype(object)
    zoom_end = np.datetime64("2019-01-01T00:00", "s").astype(object)
    zoom_mask = (unique_dates >= np.datetime64("2018-01-01")) & (
        unique_dates <= np.datetime64("2018-12-31")
    )
    zoom_dates = date_axis[zoom_mask]
    colors = ("#0072B2", "#56B4E9", "#D55E00")
    for key, label, color in zip(DEPTH_KEYS, DEPTH_LABELS, colors):
        meas_depth, model_depth = daily[key]
        ax.plot(zoom_dates, meas_depth[zoom_mask], lw=1.0, color=color,
                label=f"measured {label}")
        ax.plot(zoom_dates, model_depth[zoom_mask], lw=1.0, color=color,
                ls="--", alpha=0.85, label=f"model {label}")
    ax.set_xlim(zoom_start, zoom_end)
    ax.set_xlabel("Month in 2018", fontsize=12)
    ax.set_ylabel("Temperature (°C)", fontsize=12)
    ax.set_title("One year closely: 2018", fontsize=12)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)

    ax = axes[2]
    width = 0.25
    month_x = np.arange(1, 13)
    for j, (key, label, color) in enumerate(zip(
        DEPTH_KEYS, DEPTH_LABELS,
        ("#0072B2", "#56B4E9", "#D55E00")
    )):
        means = [row["mean_error_k"] for row in monthly_error[key]]
        ax.bar(month_x + (j - 1) * width, means, width=width, label=label,
               color=color)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Mean error, model minus measured (K)", fontsize=12)
    ax.set_title("Monthly mean error, 2016-2025", fontsize=12)
    ax.set_xticks(month_x)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, axis="y", lw=0.5)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "soil_temperature.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Fitted alpha {alpha:.4e} m2/s on 2015; 2016-2025 MAE "
        f"{overall['t020_c']['mae_k']:.3f}, {overall['t050_c']['mae_k']:.3f}, "
        f"{overall['t100_c']['mae_k']:.3f} K at 20, 50, 100 cm"
    )
    print(
        "EMA baseline MAE: "
        + ", ".join(
            f"{baselines['exponential_running_mean'][key]['mae_k']:.3f}"
            for key in DEPTH_KEYS
        )
        + " K; tau days: "
        + ", ".join(
            f"{baselines['exponential_running_mean'][key]['tau_days']:.2f}"
            for key in DEPTH_KEYS
        )
    )
    print(
        f"Wave estimates: amplitude {wave['alpha_from_amplitude_m2_per_s']:.3e}, "
        f"phase {wave['alpha_from_phase_m2_per_s']:.3e} m2/s"
    )
    print(
        f"Bottom 20 vs 15 m max difference at 100 cm: "
        f"{bottom_check['max_abs_difference_k']['20_vs_15'][2]:.4f} K"
    )
    print(
        "Time-step check (0.5 h vs 1 h) max abs difference at 20/50/100 cm: "
        + ", ".join(f"{v:.4f}" for v in time_step_check["max_abs_difference_k"])
        + " K"
    )


if __name__ == "__main__":
    main()
