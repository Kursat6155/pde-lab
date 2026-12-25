"""What a fixed summer ground temperature is worth: Potsdam 100 cm."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdelab import data, ground_rating as gr, soil

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    raw = data.load_potsdam_soil_temperature()
    reg = soil.regularise_potsdam(raw)
    years = reg["year"]
    month = reg["month"]
    sel = years >= 2016
    ground_c = reg["t100_c"][sel]
    month_eval = month[sel]
    finite = np.isfinite(ground_c)
    summer = finite & ((month_eval == 7) | (month_eval == 8))
    fixed_summer_c = float(np.mean(ground_c[summer]))

    resistivities = (0.7, 1.0, 1.5, 2.5)
    base_resistance = gr.total_resistance_for_resistivity(1.0)
    fixed_current = float(
        gr.allowable_current(fixed_summer_c, base_resistance)
    )
    hourly_current = gr.allowable_current(ground_c, base_resistance)
    headroom = gr.headroom_summary(hourly_current, fixed_current)
    monthly = gr.monthly_summary(
        ground_c, month_eval, hourly_current, fixed_current
    )

    # Daily mean ground temperature and daily allowable current.
    dates = reg["time"][sel].astype("datetime64[D]")
    date_values, inverse = np.unique(dates[finite], return_inverse=True)
    t_finite = ground_c[finite]
    sums = np.bincount(inverse, weights=t_finite)
    counts = np.bincount(inverse)
    daily_mean_c = sums / counts
    daily_current = gr.allowable_current(daily_mean_c, base_resistance)
    daily_months = (
        date_values.astype("datetime64[M]").astype(int) % 12 + 1
    )
    monthly_daily = []
    for m in range(1, 13):
        msel = daily_months == m
        monthly_daily.append({
            "month": m,
            "n_days": int(np.sum(msel)),
            "daily_mean_allowable_a": (
                float(np.mean(daily_current[msel])) if np.any(msel) else None
            ),
            "daily_mean_ground_c": (
                float(np.mean(daily_mean_c[msel])) if np.any(msel) else None
            ),
        })
    daily = {
        "n_days": int(len(daily_mean_c)),
        "mean_daily_allowable_a": float(np.mean(daily_current)),
        "min_daily_allowable_a": float(np.min(daily_current)),
        "max_daily_allowable_a": float(np.max(daily_current)),
        "non_conservative_days": int(np.sum(daily_current < fixed_current)),
    }

    fixed_assumptions = []
    for fixed_temperature in (15.0, 20.0):
        comparison = gr.fixed_temperature_comparison(
            ground_c, fixed_temperature, base_resistance
        )
        fixed_assumptions.append({
            "fixed_temperature_c": float(fixed_temperature),
            "fixed_rating_a": float(comparison["fixed_allowable_a"]),
            "mean_gain_current_percent": float(
                comparison["mean_gain_current_percent"]
            ),
            "headroom_percent_of_fixed": float(
                comparison["headroom_percent_of_fixed"]
            ),
            "non_conservative_hours": int(
                comparison["non_conservative_hours"]
            ),
            "non_conservative_percent": float(
                comparison["non_conservative_percent"]
            ),
        })

    sensitivity = []
    for rho in resistivities:
        resistance = gr.total_resistance_for_resistivity(rho)
        fixed_rho = float(gr.allowable_current(fixed_summer_c, resistance))
        hourly_rho = gr.allowable_current(ground_c, resistance)
        summary = gr.headroom_summary(hourly_rho, fixed_rho)
        sensitivity.append({
            "soil_resistivity_k_m_per_w": float(rho),
            "total_resistance_k_m_per_w": float(resistance),
            "fixed_rating_a": fixed_rho,
            "hourly_mean_a": float(summary["mean_allowable_a"]),
            "hourly_min_a": float(summary["min_allowable_a"]),
            "hourly_max_a": float(summary["max_allowable_a"]),
            "headroom_percent_of_fixed": float(
                summary["headroom_percent_of_fixed"]
            ),
            "non_conservative_hours": int(summary["non_conservative_hours"]),
            "non_conservative_percent": float(
                summary["non_conservative_percent"]
            ),
        })

    results = {
        "scope": (
            "temperature-only teaching comparison on the illustrative cable; "
            "soil moisture is not measured; not a rating method for real "
            "installations"
        ),
        "period": {"first_year": 2016, "last_year": 2025,
                   "n_finite_hours": int(np.sum(finite))},
        "fixed_summer_temperature_c": fixed_summer_c,
        "fixed_summer_definition": (
            "mean of finite hourly 100 cm measured temperatures in July and "
            "August 2016-2025"
        ),
        "base": {
            "soil_resistivity_k_m_per_w": 1.0,
            "total_resistance_k_m_per_w": float(base_resistance),
            "fixed_rating_a": fixed_current,
            "hourly": headroom,
            "daily": daily,
            "monthly_daily": monthly_daily,
        },
        "monthly": monthly,
        "fixed_assumptions": fixed_assumptions,
        "sensitivity": sensitivity,
        "temperature_vs_resistivity": {
            "temperature_hourly_ratio_max_to_min": float(
                np.nanmax(hourly_current) / np.nanmin(hourly_current)
            ),
            "fixed_rating_ratio_rho_0_7_to_2_5": float(
                sensitivity[0]["fixed_rating_a"] / sensitivity[-1]["fixed_rating_a"]
            ),
            "note": (
                "At fixed resistivity the measured 100 cm temperature changes "
                "the allowable current by the first ratio; changing soil "
                "resistivity from 0.7 to 2.5 K m/W changes the fixed rating by "
                "the second. Here the resistivity choice matters more."
            ),
        },
        "disclaimer": (
            "This is not a rating method for real installations: it uses one "
            "illustrative cable, measured temperature at one station and no "
            "soil moisture, drying, dielectric or screen losses, or thermal "
            "history."
        ),
    }
    (RESULTS / "ground_rating_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ax = axes[0]
    months = np.arange(1, 13)
    means = []
    lows = []
    highs = []
    for m in range(1, 13):
        sel_m = (month_eval == m) & np.isfinite(hourly_current)
        means.append(float(np.mean(hourly_current[sel_m])))
        lows.append(float(np.min(hourly_current[sel_m])))
        highs.append(float(np.max(hourly_current[sel_m])))
    ax.fill_between(months, lows, highs, color="#56B4E9", alpha=0.35,
                    label="hourly range")
    ax.plot(months, means, "o-", color="#0072B2", lw=1.6, label="monthly mean")
    ax.axhline(fixed_current, color="#D55E00", ls="--", lw=1.4,
               label=f"fixed summer {fixed_summer_c:.1f} °C")
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Allowable current (A)", fontsize=12)
    ax.set_title("Hourly allowable current by month", fontsize=12)
    ax.set_xticks(months)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[1]
    ax.hist(hourly_current[finite], bins=60, color="#0072B2", alpha=0.75)
    ax.axvline(fixed_current, color="#D55E00", ls="--", lw=1.4,
               label=f"fixed {fixed_current:.0f} A")
    ax.axvline(float(np.mean(hourly_current[finite])), color="black",
               ls=":", lw=1.2,
               label=f"hourly mean {np.mean(hourly_current[finite]):.0f} A")
    ax.set_xlabel("Allowable current (A)", fontsize=12)
    ax.set_ylabel("Hours", fontsize=12)
    ax.set_title(
        f"Distribution 2016-2025 ({headroom['non_conservative_hours']} h below fixed)",
        fontsize=12,
    )
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, axis="y", lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[2]
    rhos = [row["soil_resistivity_k_m_per_w"] for row in sensitivity]
    fixed_vals = [row["fixed_rating_a"] for row in sensitivity]
    mean_vals = [row["hourly_mean_a"] for row in sensitivity]
    min_vals = [row["hourly_min_a"] for row in sensitivity]
    max_vals = [row["hourly_max_a"] for row in sensitivity]
    ax.plot(rhos, fixed_vals, "o-", color="#D55E00", lw=1.6,
            label="fixed summer rating")
    ax.plot(rhos, mean_vals, "s--", color="#0072B2", lw=1.4,
            label="mean measured hourly")
    ax.fill_between(rhos, min_vals, max_vals, color="#56B4E9", alpha=0.25,
                    label="hourly min-max")
    ax.set_xlabel("Soil resistivity (K m/W)", fontsize=12)
    ax.set_ylabel("Allowable current (A)", fontsize=12)
    ax.set_title("Resistivity sensitivity", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "ground_temperature_rating.png",
                bbox_inches="tight")
    plt.close(fig)

    print(
        f"Fixed summer {fixed_summer_c:.3f} °C gives {fixed_current:.1f} A; "
        f"hourly mean {headroom['mean_allowable_a']:.1f} A, "
        f"non-conservative {headroom['non_conservative_hours']} h "
        f"({headroom['non_conservative_percent']:.2f} %)"
    )
    print(
        f"Mean gain in current {headroom['mean_gain_current_percent']:.2f} %; "
        f"mean gain in I^2 (permissible heat) "
        f"{headroom['headroom_percent_of_fixed']:.2f} % of I_fixed^2*h; "
        f"rho 0.7->2.5 changes fixed rating by factor "
        f"{results['temperature_vs_resistivity']['fixed_rating_ratio_rho_0_7_to_2_5']:.3f}"
    )
    for row in fixed_assumptions:
        print(
            f"Fixed {row['fixed_temperature_c']:.0f} degC: "
            f"{row['fixed_rating_a']:.1f} A, unsafe "
            f"{row['non_conservative_hours']} h "
            f"({row['non_conservative_percent']:.2f} %)"
        )


if __name__ == "__main__":
    main()
