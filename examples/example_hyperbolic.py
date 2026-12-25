"""Wave equation, characteristics, plucked string Gibbs overshoot and membrane."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jv

from pdelab import hyperbolic

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    # Leapfrog against d'Alembert and numerical dispersion.
    c = 1.0
    N = 320
    x_nodes = np.linspace(0.0, 1.0, N + 1)
    dx = 1.0 / N
    t_end = 0.2
    dt = 0.5 * dx / c
    n_steps = int(round(t_end / dt))
    def initial(x):
        return np.exp(-((x - 0.5) / 0.07) ** 2)
    trace = hyperbolic.leapfrog_1d(
        x_nodes, c=c, initial=initial, dt=dt, n_steps=n_steps,
        bc_left=0.0, bc_right=0.0,
    )
    exact = hyperbolic.d_alembert_displacement(
        x_nodes, trace.times[-1], c, initial
    )
    wave_error = float(np.max(np.abs(trace.displacement[-1] - exact)))
    k_test = 2.0 * np.pi
    omega_num, ratio = hyperbolic.numerical_dispersion(
        k_test, c=c, dx=dx, dt=dt
    )
    phase_ratio = float(ratio)

    # Plucked string Fourier series and Gibbs overshoot.
    x0 = 0.3
    length = 1.0
    height = 0.1
    n_terms = 200
    x_plot = np.linspace(0.0, length, 801)
    slope_fraction_20 = hyperbolic.plucked_slope_gibbs_fraction(
        20, x0=x0, length=length, height=height, n_points=30001
    )
    slope_fraction_200 = hyperbolic.plucked_slope_gibbs_fraction(
        200, x0=x0, length=length, height=height, n_points=30001
    )
    square_fraction_50 = hyperbolic.gibbs_partial_sum_fraction(50)
    square_fraction_200 = hyperbolic.gibbs_partial_sum_fraction(200)
    gibbs_limit = hyperbolic.gibbs_limit_fraction()
    slope_jump = height / x0 + height / (length - x0)

    # Round membrane: Bessel zeros, frequencies and numerical eigenvalues.
    membrane_rows = []
    n_eig = 400
    for m in (0, 1, 2):
        exact_zero = float(hyperbolic.bessel_zeros(m, 1)[0])
        numeric_zero = float(
            hyperbolic.radial_eigenvalues(n_eig, radius=1.0, m=m, n_modes=1)[0]
        )
        membrane_rows.append(
            {
                "m": m,
                "n": 1,
                "exact_zero": exact_zero,
                "numeric_zero": numeric_zero,
                "abs_error": abs(numeric_zero - exact_zero),
                "frequency_hz": exact_zero / (2.0 * np.pi),
            }
        )
    frequencies = hyperbolic.membrane_frequencies(1.0, 1.0, n_radial=2)

    results = {
        "wave": {
            "n_cells": N,
            "dx": dx,
            "dt": dt,
            "courant": hyperbolic.cfl_number(c, dt, dx),
            "t_end": float(trace.times[-1]),
            "error_vs_dalembert": wave_error,
            "dispersion_k": k_test,
            "dispersion_frequency_numeric": float(omega_num),
            "dispersion_phase_speed_ratio": phase_ratio,
            "domain_of_dependence_example": list(
                hyperbolic.domain_of_dependence(0.5, 0.2, c)
            ),
        },
        "plucked_string": {
            "pluck_x0": x0,
            "length": length,
            "height": height,
            "slope_left": height / x0,
            "slope_right": -height / (length - x0),
            "slope_jump": slope_jump,
            "gibbs_limit_fraction": gibbs_limit,
            "square_overshoot_n50": square_fraction_50,
            "square_overshoot_n200": square_fraction_200,
            "slope_overshoot_n20": slope_fraction_20,
            "slope_overshoot_n200": slope_fraction_200,
        },
        "membrane": {
            "radius": 1.0,
            "wave_speed": 1.0,
            "n_eig": n_eig,
            "first_modes": membrane_rows,
            "frequencies": frequencies,
        },
    }
    (RESULTS / "hyperbolic_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    # Figure 1: string, characteristics and Gibbs.
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.6))
    ax = axes[0, 0]
    for direction, color, label in (
        (1, "#D55E00", "right-going characteristic"),
        (-1, "#0072B2", "left-going characteristic"),
    ):
        t_path, x_path = hyperbolic.reflected_characteristic_path(
            x0, direction, c=1.0, t_max=0.5, length=1.0, n_points=801
        )
        ax.plot(x_path, t_path, color=color, lw=2.2, label=label)
    ax.scatter([x0], [0.0], color="black", s=36, zorder=5,
               label="pluck point")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")
    ax.set_title("Characteristics from the pluck and their reflections")
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    ax = axes[0, 1]
    for tt in (0.0, 0.1, 0.2):
        y = hyperbolic.plucked_string_fourier(
            x_plot, tt, c=1.0, x0=x0, length=length, height=height,
            n_terms=n_terms,
        )
        ax.plot(x_plot, y, lw=1.4, label=f"t = {tt:.1f} s")
    ax.plot(
        x_plot,
        hyperbolic.plucked_string_initial(x_plot, x0=x0, length=length, height=height),
        color="#555555", ls=":", lw=1.0, label="initial triangle",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("Displacement")
    ax.set_title(f"Plucked string Fourier series, N = {n_terms}")
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1, 0]
    x_near = np.linspace(x0 - 0.12, x0 + 0.12, 6001)
    for nt in (20, 80, 200):
        slope = hyperbolic.plucked_string_slope_fourier(
            x_near, 0.0, x0=x0, length=length, height=height, n_terms=nt
        )
        ax.plot(x_near, slope, lw=1.1, label=f"N = {nt}")
    ax.axhline(height / x0, color="#555555", ls="--", lw=0.8)
    ax.axhline(-height / (length - x0), color="#555555", ls="--", lw=0.8)
    ax.axvline(x0, color="#D55E00", ls=":", lw=1.0)
    ax.set_xlabel("x")
    ax.set_ylabel("Slope")
    ax.set_title("Slope series near the pluck: Gibbs overshoot")
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1, 1]
    terms = np.array([10, 20, 40, 80, 160, 320])
    square_values = [hyperbolic.gibbs_partial_sum_fraction(int(nt))
                     for nt in terms]
    slope_values = [
        hyperbolic.plucked_slope_gibbs_fraction(
            int(nt), x0=x0, length=length, height=height, n_points=20001
        )
        for nt in terms
    ]
    ax.semilogx(terms, square_values, "o-", color="#0072B2", lw=1.2,
                label="square-wave series")
    ax.semilogx(terms, slope_values, "s-", color="#D55E00", lw=1.2,
                label="plucked-string slope series")
    ax.axhline(gibbs_limit, color="black", ls="--", lw=1.0,
               label=f"limit {100 * gibbs_limit:.3f} %")
    ax.set_xlabel("Terms kept")
    ax.set_ylabel("Overshoot / jump")
    ax.set_title("Gibbs overshoot approaches 8.949 % of the jump")
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "string_gibbs.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: membrane modes and eigenvalue errors.
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.2))
    grid = np.linspace(-1.05, 1.05, 240)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    R = np.hypot(X, Y)
    Theta = np.arctan2(Y, X)
    modes = [(0, 1), (1, 1), (2, 1)]
    for ax, (m, n) in zip(axes.flat[:3], modes):
        zero = hyperbolic.bessel_zeros(m, n)[-1]
        shape = jv(m, zero * R) * np.cos(m * Theta)
        shape = np.where(R <= 1.0, shape, np.nan)
        im = ax.pcolormesh(X, Y, shape, cmap="RdBu_r", shading="auto",
                           vmin=-1.0, vmax=1.0)
        circle = plt.Circle((0, 0), 1.0, fill=False, color="black", lw=0.8)
        ax.add_patch(circle)
        ax.set_aspect("equal")
        ax.set_title(f"J_{m}(j_{{{m},{n}}} r) cos({m} theta), "
                     f"zero = {zero:.6f}")
        ax.set_xlabel("x / R")
        ax.set_ylabel("y / R")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = axes[1, 1]
    for m in (0, 1, 2):
        exact = hyperbolic.bessel_zeros(m, 1)[0]
        cells = [50, 100, 200, 400, 800]
        errors = [
            abs(hyperbolic.radial_eigenvalues(nc, m=m, n_modes=1)[0] - exact)
            for nc in cells
        ]
        ax.loglog(cells, errors, "o-", lw=1.2, label=f"m = {m}")
    ax.set_xlabel("Radial cells")
    ax.set_ylabel("Absolute error of first zero")
    ax.set_title("Radial eigenvalue convergence (second order)")
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "membrane_modes.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Wave error {wave_error:.2e}, phase ratio {phase_ratio:.5f}; "
        f"Gibbs limit {100 * gibbs_limit:.4f} %; slope N=200 "
        f"{100 * slope_fraction_200:.4f} %"
    )
    for row in membrane_rows:
        print(
            f"m={row['m']}: exact {row['exact_zero']:.6f}, "
            f"numeric {row['numeric_zero']:.6f}, "
            f"error {row['abs_error']:.2e}"
        )


if __name__ == "__main__":
    main()
