"""Exact checks for the finite-volume elliptic solvers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdelab import elliptic

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Manufactured variable-conductivity solution.
    n = 40
    xf = np.linspace(0.0, 1.0, n + 1)
    yf = xf.copy()
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    bc = {
        "left": ("dirichlet", elliptic.manufactured_solution(np.zeros_like(yc), yc)[0]),
        "right": ("dirichlet", elliptic.manufactured_solution(np.ones_like(yc), yc)[0]),
        "bottom": ("dirichlet", elliptic.manufactured_solution(xc, np.zeros_like(xc))[0]),
        "top": ("dirichlet", elliptic.manufactured_solution(xc, np.ones_like(xc))[0]),
    }
    def k_fun(x, y):
        return elliptic.manufactured_solution(x, y)[1]

    def s_fun(x, y):
        return elliptic.manufactured_solution(x, y)[2]
    T = elliptic.solve_poisson(xf, yf, k_fun, s_fun, bc)
    exact = elliptic.manufactured_solution(X, Y)[0]
    manufactured_error = float(np.max(np.abs(T - exact)))

    # Harmonic sine mode on a rectangle.
    n_rect = 80
    xf_r = np.linspace(0.0, 1.0, n_rect + 1)
    yf_r = xf_r.copy()
    xc_r = 0.5 * (xf_r[:-1] + xf_r[1:])
    yc_r = 0.5 * (yf_r[:-1] + yf_r[1:])
    Xr, Yr = np.meshgrid(xc_r, yc_r, indexing="ij")
    bc_r = {
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
        "top": ("dirichlet", np.sin(np.pi * xc_r)),
    }
    T_r = elliptic.solve_poisson(xf_r, yf_r, 1.0, 0.0, bc_r)
    exact_r = elliptic.laplace_rectangle_sine(Xr, Yr)
    rectangle_centre = float(
        T_r[np.argmin(np.abs(xc_r - 0.5)), np.argmin(np.abs(yc_r - 0.5))]
    )
    exact_centre = float(elliptic.laplace_rectangle_sine(0.5, 0.5))
    rectangle_error = float(np.max(np.abs(T_r - exact_r)))

    # Constant top Fourier series on a non-square rectangle, off-centre.
    top_width, top_height = 1.2, 0.8
    nx_top, ny_top = 48, 32
    xf_top = np.linspace(0.0, top_width, nx_top + 1)
    yf_top = np.linspace(0.0, top_height, ny_top + 1)
    xc_top = 0.5 * (xf_top[:-1] + xf_top[1:])
    yc_top = 0.5 * (yf_top[:-1] + yf_top[1:])
    bc_top = {
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
        "top": ("dirichlet", 1.0),
    }
    T_top = elliptic.solve_poisson(xf_top, yf_top, 1.0, 0.0, bc_top)
    top_points = []
    for i_idx, j_idx in ((12, 8), (28, 14), (36, 6), (18, 24)):
        x_point = float(xc_top[i_idx])
        y_point = float(yc_top[j_idx])
        numeric = float(T_top[i_idx, j_idx])
        series = float(elliptic.laplace_rectangle_fourier(
            np.array([x_point]), np.array([y_point]),
            width=top_width, height=top_height, n_terms=999,
        )[0])
        top_points.append({
            "x": x_point,
            "y": y_point,
            "numeric": numeric,
            "series": series,
            "error": numeric - series,
        })
    top_series_error = float(max(abs(p["error"]) for p in top_points))

    # Radial Poisson equation in a disc.
    n_rad = 80
    rf = elliptic.radial_faces(0.0, 1.0, n_rad)
    T_disc = elliptic.solve_radial(
        rf, 1.0, 1.0, {"outer": ("dirichlet", 0.0)}
    )
    rc = 0.5 * (rf[:-1] + rf[1:])
    disc_exact = elliptic.poisson_disc(rc)
    disc_error = float(np.max(np.abs(T_disc - disc_exact)))
    disc_centre = float(T_disc[0])

    # Poisson integral formula on the disc.
    def boundary_fn(phi: np.ndarray) -> np.ndarray:
        return 1.0 + 0.5 * np.cos(phi) + 0.25 * np.sin(2.0 * phi)

    r_q, theta_q = 0.4, 0.7
    integral_value = elliptic.poisson_integral_disc(
        boundary_fn, r_q, theta_q, n_quad=1024
    )
    integral_exact = 1.0 + 0.5 * r_q * np.cos(theta_q) + 0.25 * r_q ** 2 * np.sin(
        2.0 * theta_q
    )
    integral_error = float(abs(integral_value - integral_exact))

    results = {
        "manufactured": {
            "n_cells": n,
            "max_error": manufactured_error,
            "conductivity": "k = 1.5 + 0.4 x - 0.2 y",
        },
        "laplace_rectangle_sine": {
            "n_cells": n_rect,
            "max_error": rectangle_error,
            "centre_value": rectangle_centre,
            "centre_exact": exact_centre,
        },
        "laplace_rectangle_constant_top": {
            "width": top_width,
            "height": top_height,
            "n_cells": [nx_top, ny_top],
            "n_terms": 999,
            "off_centre_points": top_points,
            "max_error": top_series_error,
        },
        "poisson_disc": {
            "n_cells": n_rad,
            "max_error": disc_error,
            "centre_value": disc_centre,
            "centre_exact": 0.25,
        },
        "poisson_integral_disc": {
            "r": r_q,
            "theta": theta_q,
            "value": float(integral_value),
            "exact": float(integral_exact),
            "error": integral_error,
        },
    }
    (RESULTS / "elliptic_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(
        f"Manufactured error {manufactured_error:.3e}; "
        f"rectangle error {rectangle_error:.3e}; "
        f"disc error {disc_error:.3e}; "
        f"Poisson integral error {integral_error:.2e}"
    )


if __name__ == "__main__":
    main()
