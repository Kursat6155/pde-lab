"""Nonlinear steady cable heating: R(T) runaway and drying soil."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

from pdelab import cable_transient as ct, runaway

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    data = ct.ILLUSTRATIVE_CABLE
    grid = ct.build_cable_grid(h_fine=0.002)
    s_pde = ct.solve_steady_cable(grid)["thermal_resistance_k_m_per_w"]
    analytic = ct.analytic_total_resistance()

    # 1. Conductor resistance grows with temperature.
    lumped_analytic = runaway.lumped_critical_current(
        analytic["total_k_m_per_w"]
    )
    lumped_pde = runaway.lumped_critical_current(s_pde)
    critical = runaway.critical_current_pde(grid)
    r90 = runaway.conductor_resistance_ohm_per_m(90.0)
    current_90 = runaway.moist_rating_current(s_pde)

    currents = np.linspace(0.0, 0.995 * critical["critical_current_a"], 200)
    pde_temperature = np.array([
        runaway.solve_steady_resistance_pde(
            grid, float(current)
        )["conductor_temperature_c"]
        for current in currents
    ])
    r20 = float(data["conductor_r20_ohm_per_m"])
    alpha = float(data["conductor_alpha_per_k"])
    lumped_temperature = []
    for current in currents:
        product = current ** 2 * r20 * alpha * analytic["total_k_m_per_w"]
        if product >= 1.0:
            lumped_temperature.append(float("nan"))
        else:
            rise = (
                current ** 2 * r20 * analytic["total_k_m_per_w"] /
                (1.0 - product)
            )
            lumped_temperature.append(20.0 + rise)
    lumped_temperature = np.array(lumped_temperature)

    conductor = {
        "r20_ohm_per_m": r20,
        "alpha_per_k": alpha,
        "r90_ohm_per_m": float(r90),
        "lumped_analytic": lumped_analytic,
        "lumped_pde_resistance": lumped_pde,
        "pde_critical": critical,
        "critical_difference_analytic_vs_pde_pct": float(
            100.0 * (lumped_analytic["critical_current_a"] -
                     critical["critical_current_a"]) /
            critical["critical_current_a"]
        ),
        "current_at_90_c_A": current_90,
        "ratio_90_c_to_critical": float(
            current_90 / critical["critical_current_a"]
        ),
        "r90_times_current90_squared_k_per_m": float(
            r90 * current_90 ** 2
        ),
        "note": (
            "The insulation temperature limit 90 °C is reached at about "
            f"{100 * current_90 / critical['critical_current_a']:.1f} % of the "
            "critical current, long before the no-steady-state current."
        ),
    }

    # 2. Exact Kirchhoff check for drying soil with isothermal surfaces.
    check = runaway.drying_kirchhoff_check(n_cells=640)
    profile = runaway.drying_radial_profile(n_cells=640)

    # 3. Rating loss of the drying two-zone soil against all-moist soil.
    moist_rating = runaway.moist_rating_current(s_pde)

    def drying_objective(current: float) -> float:
        result = runaway.solve_steady_drying_cable(grid, current)
        if not result["converged"]:
            raise RuntimeError("drying Picard iteration did not converge")
        return result["conductor_temperature_c"] - 90.0

    dry_rating = optimize.brentq(
        drying_objective, 0.88 * moist_rating, moist_rating,
        xtol=0.05, rtol=1e-4, maxiter=30,
    )
    dry_state = runaway.solve_steady_drying_cable(grid, dry_rating)
    exact_kirchhoff = runaway.exact_drying_rating_buried()
    drying = {
        "soil_critical_temperature_c": float(
            data["soil_critical_temperature_c"]
        ),
        "k_moist_w_per_m_k": float(data["soil_conductivity_w_per_m_k"]),
        "k_dry_w_per_m_k": float(
            data["soil_conductivity_w_per_m_k"] *
            data["dry_soil_conductivity_factor"]
        ),
        "include_conductor_resistance_temperature": True,
        "moist_rating_a": float(moist_rating),
        "drying_rating_a": float(dry_rating),
        "rating_loss_percent": float(
            100.0 * (moist_rating - dry_rating) / moist_rating
        ),
        "drying_state": {
            "conductor_temperature_c": dry_state["conductor_temperature_c"],
            "iterations": dry_state["iterations"],
            "converged": dry_state["converged"],
            "dry_area_m2": dry_state["dry_area_m2"],
            "dry_equivalent_radius_m": float(
                np.sqrt(dry_state["dry_area_m2"] / np.pi)
            ),
        },
        "exact_kirchhoff_buried": exact_kirchhoff,
        "pde_minus_exact_rating_percent": float(
            100.0 * (dry_rating - exact_kirchhoff["rating_current_a"])
            / exact_kirchhoff["rating_current_a"]
        ),
        "hysteresis_modelled": False,
        "note": (
            "Hysteresis is not modelled: the soil returns immediately to "
            "moist conductivity when it cools below the critical temperature."
        ),
    }

    results = {
        "inputs": data,
        "grid": {
            "h_fine_m": 0.002,
            "n_cells": int(grid.n_cells),
            "pde_total_resistance_k_m_per_w": float(s_pde),
            "analytic_total_resistance_k_m_per_w": analytic["total_k_m_per_w"],
        },
        "conductor_resistance": conductor,
        "kirchhoff_check": check,
        "drying": drying,
    }
    (RESULTS / "runaway_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ax = axes[0]
    ax.plot(currents, lumped_temperature, color="#0072B2", lw=1.5,
            label="lumped formula")
    ax.plot(currents, pde_temperature, color="#D55E00", ls="--", lw=1.4,
            label="PDE with local R(T)")
    ax.axhline(90.0, color="black", ls=":", lw=1.0, label="90 °C insulation limit")
    ax.axvline(critical["critical_current_a"], color="#555555", ls="--", lw=1.0,
               label=f"critical {critical['critical_current_a']:.0f} A")
    ax.set_yscale("log")
    ax.set_ylim(20.0, 2.0e4)
    ax.set_xlim(0.0, 2500.0)
    ax.set_xlabel("Current (A)", fontsize=12)
    ax.set_ylabel("Conductor temperature (°C)", fontsize=12)
    ax.set_title("Resistance growth: critical current", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = axes[1]
    ax.plot(profile["r_m"], profile["exact_temperature_c"], color="#0072B2",
            lw=1.6, label="Kirchhoff exact")
    ax.plot(profile["r_m"], profile["numerical_temperature_c"],
            color="#D55E00", ls="--", lw=1.3, label="two-zone finite volume")
    ax.axhline(profile["critical_temperature_c"], color="black", ls=":", lw=1.0,
               label="critical soil temperature")
    ax.set_xlim(0.02, 0.60)
    ax.set_ylim(18.0, 92.0)
    ax.set_xlabel("Radius (m)", fontsize=12)
    ax.set_ylabel("Temperature (°C)", fontsize=12)
    ax.set_title("Drying soil: Kirchhoff check", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axes[2]
    labels = ["all moist", "two-zone drying"]
    values = [moist_rating, dry_rating]
    bars = ax.bar(labels, values, color=["#0072B2", "#D55E00"], width=0.55)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 8.0,
                f"{value:.0f} A", ha="center", fontsize=11)
    ax.set_ylim(0.0, 1.18 * max(values))
    ax.set_ylabel("Rating current at 90 °C (A)", fontsize=12)
    ax.set_title(
        f"Rating loss from drying: {drying['rating_loss_percent']:.1f} %",
        fontsize=12,
    )
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.25, axis="y", lw=0.5)
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "runaway_drying.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Critical current lumped {lumped_analytic['critical_current_a']:.1f} A, "
        f"PDE {critical['critical_current_a']:.1f} A; 90 °C current {current_90:.1f} A"
    )
    print(
        f"Kirchhoff max temperature error {check['max_temperature_error_k']:.3f} K, "
        f"flux error {100 * check['flux_relative_error']:.3f} %"
    )
    print(
        f"Drying rating {dry_rating:.1f} A vs moist {moist_rating:.1f} A, "
        f"loss {drying['rating_loss_percent']:.2f} %; "
        f"exact Kirchhoff {exact_kirchhoff['rating_current_a']:.1f} A"
    )


if __name__ == "__main__":
    main()
