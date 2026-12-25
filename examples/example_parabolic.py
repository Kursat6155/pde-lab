"""Heat equation checks, explicit stability failure and Crank-Nicolson ringing."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdelab import parabolic

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    # Explicit stability limit, deliberately crossed.
    n = 100
    xf = np.linspace(0.0, 1.0, n + 1)
    x = 0.5 * (xf[:-1] + xf[1:])
    dx = 1.0 / n
    alpha = 1.0
    limit = parabolic.explicit_stability_limit(dx, alpha, dim=1)
    initial = np.exp(-((x - 0.5) / 0.01) ** 2)
    n_steps = 120
    stable_dt = 0.9 * limit
    unstable_dt = 1.05 * limit
    bc = {"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)}
    stable = parabolic.solve_heat_1d(
        xf, k=alpha, initial=initial, dt=stable_dt, n_steps=n_steps,
        theta=0.0, bc=bc,
    )
    unstable = parabolic.solve_heat_1d(
        xf, k=alpha, initial=initial, dt=unstable_dt, n_steps=n_steps,
        theta=0.0, bc=bc,
    )
    stable_max = np.max(np.abs(stable.temperature), axis=1)
    unstable_max = np.max(np.abs(unstable.temperature), axis=1)

    # Crank-Nicolson ringing on a step, compared with implicit Euler.
    ringing_cn = parabolic.cn_ringing_example(
        n_cells=80, dt=0.01, n_steps=1, theta=0.5
    )
    ringing_ie = parabolic.cn_ringing_example(
        n_cells=80, dt=0.01, n_steps=1, theta=1.0
    )
    x_step = ringing_cn.x
    initial_step = np.where(x_step < 0.5, 1.0, 0.0)

    # Exact solution checks at one reference grid.
    n_mode = 80
    xf_mode = np.linspace(0.0, 1.0, n_mode + 1)
    x_mode = 0.5 * (xf_mode[:-1] + xf_mode[1:])
    dt_mode = 0.25 / n_mode
    mode = parabolic.solve_heat_1d(
        xf_mode, k=1.0, initial=np.sin(np.pi * x_mode), dt=dt_mode,
        n_steps=int(round(0.1 / dt_mode)), theta=0.5,
        bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
    )
    mode_exact = parabolic.mode_decay_1d(x_mode, mode.times[-1])
    mode_error = float(np.max(np.abs(mode.temperature[-1] - mode_exact)))

    n_sim = 160
    xf_sim = np.linspace(0.0, 4.0, n_sim + 1)
    x_sim = 0.5 * (xf_sim[:-1] + xf_sim[1:])
    dx_sim = 4.0 / n_sim
    dt_sim = dx_sim / 8.0
    sim = parabolic.solve_heat_1d(
        xf_sim, k=1.0, initial=0.0, dt=dt_sim,
        n_steps=int(round(0.2 / dt_sim)), theta=0.5,
        bc={"left": ("dirichlet", 1.0), "right": ("dirichlet", 0.0)},
    )
    sim_exact = parabolic.erfc_similarity(x_sim, sim.times[-1])
    sim_error = float(np.max(np.abs(sim.temperature[-1] - sim_exact)))

    omega = 2.0 * np.pi
    n_per = 96
    xf_per = np.linspace(0.0, 5.0, n_per + 1)
    x_per = 0.5 * (xf_per[:-1] + xf_per[1:])
    dx_per = 5.0 / n_per
    dt_per = 0.04 * dx_per
    n_per_steps = int(round(2.0 / dt_per))
    dt_per = 2.0 / n_per_steps
    per = parabolic.solve_heat_1d(
        xf_per, k=1.0,
        initial=parabolic.periodic_surface_temperature(x_per, 0.0, omega),
        dt=dt_per, n_steps=n_per_steps, theta=0.5,
        bc={"left": ("dirichlet", lambda t: np.cos(omega * t)),
            "right": ("neumann", 0.0)},
    )
    per_exact = parabolic.periodic_surface_temperature(
        x_per, per.times[-1], omega
    )
    per_error = float(np.max(np.abs(per.temperature[-1] - per_exact)))

    results = {
        "explicit_stability": {
            "n_cells": n,
            "dx": dx,
            "alpha": alpha,
            "limit_dt": limit,
            "stable_dt": stable_dt,
            "unstable_dt": unstable_dt,
            "n_steps": n_steps,
            "initial_max": float(np.max(np.abs(initial))),
            "stable_final_max": float(stable_max[-1]),
            "unstable_final_max": float(unstable_max[-1]),
        },
        "cn_ringing": {
            "n_cells": 80,
            "dt": 0.01,
            "n_steps": 1,
            "cn_min": float(ringing_cn.temperature[-1].min()),
            "cn_max": float(ringing_cn.temperature[-1].max()),
            "implicit_euler_min": float(ringing_ie.temperature[-1].min()),
            "implicit_euler_max": float(ringing_ie.temperature[-1].max()),
        },
        "exact_checks": {
            "mode_decay_error_n80": mode_error,
            "similarity_erfc_error_n160": sim_error,
            "periodic_surface_error_n96": per_error,
            "periodic_surface_phase_lag_at_x1": float(
                np.sqrt(omega / 2.0) * 1.0
            ),
        },
    }
    (RESULTS / "parabolic_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax = axes[0]
    ax.semilogy(stable.times, np.maximum(stable_max, 1e-16), color="#0072B2",
                lw=1.5, label=f"explicit, dt = 0.9 limit ({stable_dt:.1e} s)")
    ax.semilogy(unstable.times, np.maximum(unstable_max, 1e-16),
                color="#D55E00", lw=1.5,
                label=f"explicit, dt = 1.05 limit ({unstable_dt:.1e} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Maximum |T|")
    ax.set_title("Explicit stability limit crossed on purpose")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7.2)

    ax = axes[1]
    ax.plot(x_step, ringing_cn.temperature[-1], color="#D55E00", lw=1.4,
            label="Crank-Nicolson (theta = 0.5)")
    ax.plot(x_step, ringing_ie.temperature[-1], color="#0072B2", lw=1.4,
            label="Implicit Euler (theta = 1)")
    ax.plot(x_step, initial_step, color="#555555", ls=":", lw=1.0,
            label="initial step")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel("Temperature")
    ax.set_title("Crank-Nicolson ringing on a step, one step of 0.01 s")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7.2)
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "parabolic_stability.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Explicit limit {limit:.2e} s: stable final max {stable_max[-1]:.3f}, "
        f"unstable final max {unstable_max[-1]:.1f}"
    )
    print(
        f"CN ringing min {ringing_cn.temperature[-1].min():.3f}, "
        f"implicit Euler min {ringing_ie.temperature[-1].min():.3f}"
    )
    print(
        f"Exact errors: mode {mode_error:.2e}, erfc {sim_error:.2e}, "
        f"periodic {per_error:.2e}"
    )


if __name__ == "__main__":
    main()
