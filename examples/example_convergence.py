"""Convergence of every solver against grid spacing."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jn_zeros

from pdelab import (beams, cable, cable_transient, data, elliptic, green,
                    hyperbolic, parabolic, runaway, soil)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def fit_order(h: list[float], error: list[float]) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(h), np.log(error), 1)
    return float(slope), float(np.exp(intercept))


def entry(name: str, expected: float, h: list[float], error: list[float],
          note: str = "") -> dict:
    observed, intercept = fit_order(h, error)
    below = bool(observed < expected - 0.1)
    return {
        "name": name,
        "expected_order": float(expected),
        "observed_order": observed,
        "below_expected": below,
        "order_fit": True,
        "h": [float(v) for v in h],
        "error": [float(v) for v in error],
        "fit_prefactor": intercept,
        "note": note if below or not note else "",
    }


def no_order_entry(
    name: str,
    h: list[float],
    error: list[float],
    *,
    finest_grid_h: float,
    remaining_uncertainty: float,
    uncertainty_unit: str,
    note: str = "",
) -> dict:
    """Entry for an irregular sequence: difference to the finest grid only."""
    return {
        "name": name,
        "expected_order": None,
        "observed_order": None,
        "below_expected": False,
        "order_fit": False,
        "h": [float(v) for v in h],
        "error": [float(v) for v in error],
        "finest_grid_h": float(finest_grid_h),
        "remaining_uncertainty": float(remaining_uncertainty),
        "remaining_uncertainty_unit": uncertainty_unit,
        "note": note or "difference to the finest grid, no clean order",
    }


def elliptic_manufactured() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    for n in (10, 20, 40, 80):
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
        hs.append(1.0 / n)
        errors.append(float(np.max(np.abs(T - exact))))
    return hs, errors


def elliptic_laplace_rectangle() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    for n in (40, 80, 160, 320):
        xf = np.linspace(0.0, 1.0, n + 1)
        yf = xf.copy()
        xc = 0.5 * (xf[:-1] + xf[1:])
        yc = 0.5 * (yf[:-1] + yf[1:])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        bc = {
            "left": ("dirichlet", 0.0),
            "right": ("dirichlet", 0.0),
            "bottom": ("dirichlet", 0.0),
            "top": ("dirichlet", np.sin(np.pi * xc)),
        }
        T = elliptic.solve_poisson(xf, yf, 1.0, 0.0, bc)
        exact = elliptic.laplace_rectangle_sine(X, Y)
        hs.append(1.0 / n)
        errors.append(float(np.max(np.abs(T - exact))))
    return hs, errors


def elliptic_radial_annulus() -> tuple[list[float], list[float]]:
    r1, r2 = 0.2, 1.0
    A = (r2 ** 2 - r1 ** 2) / 4.0 / np.log(r2 / r1)
    B = r1 ** 2 / 4.0 - A * np.log(r1)
    hs, errors = [], []
    for n in (20, 40, 80, 160):
        rf = np.linspace(r1, r2, n + 1)
        T = elliptic.solve_radial(
            rf, 1.0, 1.0,
            {"inner": ("dirichlet", 0.0), "outer": ("dirichlet", 0.0)},
        )
        r = 0.5 * (rf[:-1] + rf[1:])
        exact = -r ** 2 / 4.0 + A * np.log(r) + B
        hs.append((r2 - r1) / n)
        errors.append(float(np.max(np.abs(T - exact))))
    return hs, errors


def parabolic_mode_1d() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    for n in (20, 40, 80, 160):
        xf = np.linspace(0.0, 1.0, n + 1)
        x = 0.5 * (xf[:-1] + xf[1:])
        dx = 1.0 / n
        dt = 0.25 * dx
        trace = parabolic.solve_heat_1d(
            xf, k=1.0, initial=np.sin(np.pi * x), dt=dt,
            n_steps=int(round(0.1 / dt)), theta=0.5,
            bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
        )
        exact = parabolic.mode_decay_1d(x, trace.times[-1])
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.temperature[-1] - exact))))
    return hs, errors


def parabolic_mode_2d() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    for n in (12, 16, 24, 32):
        xf = np.linspace(0.0, 1.0, n + 1)
        yf = xf.copy()
        xc = 0.5 * (xf[:-1] + xf[1:])
        yc = 0.5 * (yf[:-1] + yf[1:])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        dx = 1.0 / n
        dt = 0.2 * dx ** 2
        n_steps = int(round(0.02 / dt))
        negative = {
            side: ("dirichlet", 0.0)
            for side in ("left", "right", "bottom", "top")
        }
        trace = parabolic.solve_heat_2d(
            xf, yf, k=1.0,
            initial=np.sin(np.pi * X) * np.sin(np.pi * Y),
            dt=dt, n_steps=n_steps, theta=0.5, bc=negative,
        )
        exact = parabolic.mode_decay_2d(
            xc, yc, trace.times[-1]
        )
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.temperature[-1] - exact))))
    return hs, errors


def parabolic_erfc() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    for n in (40, 80, 160, 320):
        xf = np.linspace(0.0, 4.0, n + 1)
        x = 0.5 * (xf[:-1] + xf[1:])
        dx = 4.0 / n
        dt = dx / 8.0
        trace = parabolic.solve_heat_1d(
            xf, k=1.0, initial=0.0, dt=dt,
            n_steps=int(round(0.2 / dt)), theta=0.5,
            bc={"left": ("dirichlet", 1.0), "right": ("dirichlet", 0.0)},
        )
        exact = parabolic.erfc_similarity(x, trace.times[-1])
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.temperature[-1] - exact))))
    return hs, errors


def parabolic_periodic() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    omega = 2.0 * np.pi
    for n in (32, 48, 64, 96):
        xf = np.linspace(0.0, 5.0, n + 1)
        x = 0.5 * (xf[:-1] + xf[1:])
        dx = 5.0 / n
        dt = 0.04 * dx
        n_steps = int(round(2.0 / dt))
        dt = 2.0 / n_steps
        trace = parabolic.solve_heat_1d(
            xf, k=1.0,
            initial=parabolic.periodic_surface_temperature(x, 0.0, omega),
            dt=dt, n_steps=n_steps, theta=0.5,
            bc={"left": ("dirichlet", lambda t: np.cos(omega * t)),
                "right": ("neumann", 0.0)},
        )
        exact = parabolic.periodic_surface_temperature(x, trace.times[-1], omega)
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.temperature[-1] - exact))))
    return hs, errors


def hyperbolic_leapfrog() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    c = 1.0

    def initial(x):
        return np.exp(-((x - 0.5) / 0.07) ** 2)
    for n_cells in (40, 80, 160, 320):
        x = np.linspace(0.0, 1.0, n_cells + 1)
        dx = 1.0 / n_cells
        dt = 0.5 * dx / c
        n_steps = int(round(0.2 / dt))
        dt = 0.2 / n_steps
        trace = hyperbolic.leapfrog_1d(
            x, c=c, initial=initial, dt=dt, n_steps=n_steps,
            bc_left=0.0, bc_right=0.0,
        )
        exact = hyperbolic.d_alembert_displacement(
            x, trace.times[-1], c, initial
        )
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.displacement[-1] - exact))))
    return hs, errors


def membrane_eigenvalue() -> tuple[list[float], list[float]]:
    exact = float(jn_zeros(0, 1)[0])
    hs, errors = [], []
    for n in (50, 100, 200, 400):
        numeric = hyperbolic.radial_eigenvalues(n, m=0, n_modes=1)[0]
        hs.append(1.0 / n)
        errors.append(float(abs(numeric - exact)))
    return hs, errors


def beam_root() -> tuple[list[float], list[float]]:
    exact = beams.CLAMPED_FREE_ROOTS[0]
    hs, errors = [], []
    for n in (40, 80, 160, 320):
        root = beams.clamped_free_beam_beta_lengths(n, n_modes=1)[0]
        hs.append(1.0 / n)
        errors.append(float(abs(root - exact)))
    return hs, errors


def plate_two_poisson() -> tuple[list[float], list[float]]:
    reference = 0.00406235
    hs, errors = [], []
    for n in (20, 40, 80, 160):
        result = beams.simply_supported_square_plate_deflection(n)
        hs.append(1.0 / n)
        errors.append(float(abs(result["coefficient"] - reference)))
    return hs, errors


def green_point_half_plane() -> tuple[list[float], list[float]]:
    x0, y0 = 0.0, 0.6
    W, H = 1.5, 1.5
    points = [(0.25, 0.8), (0.4, 0.4), (-0.3, 0.9)]
    hs, errors = [], []
    for n in (30, 60, 120, 240):
        xf = np.linspace(-W, W, n + 1)
        yf = np.linspace(0.0, H, n + 1)
        xc = 0.5 * (xf[:-1] + xf[1:])
        yc = 0.5 * (yf[:-1] + yf[1:])
        dx = 2.0 * W / n
        dy = H / n
        volume = dx * dy
        S = np.zeros((n, n))
        i = int(np.clip(np.searchsorted(xc, x0) - 1, 0, n - 2))
        j = int(np.clip(np.searchsorted(yc, y0) - 1, 0, n - 2))
        tx = (x0 - xc[i]) / (xc[i + 1] - xc[i])
        ty = (y0 - yc[j]) / (yc[j + 1] - yc[j])
        for ii, wx in ((i, 1 - tx), (i + 1, tx)):
            for jj, wy in ((j, 1 - ty), (j + 1, ty)):
                S[ii, jj] += wx * wy / volume
        bc = {
            "bottom": ("dirichlet", 0.0),
            "top": ("dirichlet", green.half_plane_green(
                xc, np.full_like(xc, H), x0=x0, y0=y0)),
            "left": ("dirichlet", green.half_plane_green(
                np.full(n, -W), yc, x0=x0, y0=y0)),
            "right": ("dirichlet", green.half_plane_green(
                np.full(n, W), yc, x0=x0, y0=y0)),
        }
        T = elliptic.solve_poisson(xf, yf, 1.0, S, bc)
        max_error = 0.0
        for px, py in points:
            val = cable.interpolate_points(
                X_coords=xc, Y_coords=yc, values=T,
                x_points=px, y_points=py,
            )
            exact = green.half_plane_green(px, py, x0=x0, y0=y0)
            max_error = max(max_error, abs(float(val) - float(exact)))
        hs.append(1.0 / n)
        errors.append(max_error)
    return hs, errors


def green_line_source() -> tuple[list[float], list[float]]:
    hs, errors = [], []
    L, T_end = 2.0, 0.1
    for n in (80, 160, 320, 640):
        rf = elliptic.radial_faces(0.0, L, n)
        dx = L / n
        dt = 0.05 * dx
        n_steps = int(round(T_end / dt))
        dt = T_end / n_steps
        rc = 0.5 * (rf[:-1] + rf[1:])
        volume = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
        source = np.zeros(n)
        source[0] = 1.0 / volume[0]
        trace = parabolic.solve_heat_radial(
            rf, k=1.0, initial=0.0, dt=dt, n_steps=n_steps, theta=0.5,
            bc={"outer": ("dirichlet", 0.0)}, source=source,
        )
        exact = green.line_source_temperature(rc, trace.times[-1])
        mask = (rc >= 0.1) & (rc <= 0.6)
        hs.append(dx)
        errors.append(float(np.max(np.abs(trace.temperature[-1][mask] - exact[mask]))))
    return hs, errors


def cable_field() -> tuple[list[float], list[float]]:
    L = 0.8
    W, H = 1.8, 1.6
    hs, errors = [], []

    def exact(x, y):
        return np.log(
            np.hypot(x, y - L) / np.hypot(x, y + L)
        ) / (2.0 * np.pi)
    for h in (0.025, 0.02, 0.0125, 0.01):
        nx = int(round(2.0 * W / h))
        ny = int(round(H / h))
        xf = np.linspace(-W, W, nx + 1)
        yf = np.linspace(-H, 0.0, ny + 1)
        xc = 0.5 * (xf[:-1] + xf[1:])
        yc = 0.5 * (yf[:-1] + yf[1:])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        dx = np.diff(xf)[:, None]
        dy = np.diff(yf)[None, :]
        volume = dx * dy
        r = np.hypot(X, Y + L)
        mask = r <= 0.025
        source = np.zeros_like(volume)
        source[mask] = 1.0 / volume[mask].sum()
        bc = {
            "top": ("dirichlet", exact(xc, np.zeros_like(xc))),
            "bottom": ("dirichlet", exact(xc, np.full_like(xc, -H))),
            "left": ("dirichlet", exact(np.full(len(yc), -W), yc)),
            "right": ("dirichlet", exact(np.full(len(yc), W), yc)),
        }
        T = elliptic.solve_poisson(xf, yf, 1.0, source, bc)
        selected = (r > 0.1) & (r < 0.15)
        err = T[selected] - exact(X[selected], Y[selected])
        hs.append(h)
        errors.append(float(np.sqrt(np.mean(err ** 2))))
    return hs, errors


def sandbox_grid() -> tuple[list[float], list[float], dict]:
    rows = data.load_sandbox_measurements()
    reference_grid = cable.build_sandbox_grid(h_fine=0.0015, h_coarse=0.015)
    reference_T = cable.solve_sandbox_temperature(
        reference_grid, ambient_c=40.0, boundary="sides_ambient"
    )
    reference = cable.predict_sandbox_rows(
        reference_grid, reference_T, rows, 40.0
    )
    hs, errors = [], []
    for h in (0.012, 0.008, 0.006, 0.004):
        grid = cable.build_sandbox_grid(h_fine=h, h_coarse=0.03)
        T = cable.solve_sandbox_temperature(
            grid, ambient_c=40.0, boundary="sides_ambient"
        )
        pred = cable.predict_sandbox_rows(grid, T, rows, 40.0)
        hs.append(h)
        errors.append(float(np.max(np.abs(pred - reference))))
    production_grid = cable.build_sandbox_grid(h_fine=0.003, h_coarse=0.03)
    production_T = cable.solve_sandbox_temperature(
        production_grid, ambient_c=40.0, boundary="sides_ambient"
    )
    production = cable.predict_sandbox_rows(
        production_grid, production_T, rows, 40.0
    )
    uncertainty = {
        "finest_grid_h": 0.0015,
        "remaining_uncertainty": float(np.max(np.abs(production - reference))),
    }
    return hs, errors, uncertainty


def soil_half_space() -> tuple[list[float], list[float]]:
    alpha = 5.0e-7
    dt_seconds = 5.0
    n_steps = 864
    surface = np.ones(n_steps + 1)
    t_end = n_steps * dt_seconds
    hs, errors = [], []
    for n in (50, 100, 200, 400):
        faces = np.linspace(0.05, 2.05, n + 1)
        result = soil.simulate_soil_temperature(
            surface, alpha, dt_hours=dt_seconds / 3600.0,
            grid_faces=faces, initial_c=0.0, eval_depths=(0.25,),
        )
        depth = 0.25 - 0.05
        exact = parabolic.erfc_similarity(
            np.array([depth]), t_end, alpha=alpha
        )[0]
        hs.append(2.0 / n)
        errors.append(float(abs(result["temperature_c"][-1, 0] - exact)))
    return hs, errors


def cable_layered_resistance() -> tuple[list[float], list[float], dict]:
    analytic = cable_transient.analytic_total_resistance()["total_k_m_per_w"]
    values = []
    for h in (0.006, 0.004, 0.003, 0.002):
        grid = cable_transient.build_cable_grid(h_fine=h)
        value = cable_transient.solve_steady_cable(grid)[
            "thermal_resistance_k_m_per_w"
        ]
        values.append(float(value))
    finest = values[-1]
    hs = [0.006, 0.004, 0.003]
    errors = [abs(value - finest) for value in values[:-1]]
    uncertainty = {
        "finest_grid_h": 0.002,
        "remaining_uncertainty": float(abs(finest - analytic)),
    }
    return hs, errors, uncertainty


def runaway_conductor_resistance() -> tuple[list[float], list[float], dict]:
    data_cable = cable_transient.ILLUSTRATIVE_CABLE
    analytic_total = cable_transient.analytic_total_resistance()[
        "total_k_m_per_w"
    ]
    r20 = data_cable["conductor_r20_ohm_per_m"]
    alpha = data_cable["conductor_alpha_per_k"]
    current = 1000.0
    q_factor = current ** 2 * r20 * analytic_total
    rise = q_factor / (1.0 - current ** 2 * r20 * alpha * analytic_total)
    values = []
    for h in (0.006, 0.004, 0.003, 0.002):
        grid = cable_transient.build_cable_grid(h_fine=h)
        result = runaway.solve_steady_resistance_pde(grid, current)
        values.append(float(result["conductor_temperature_rise_k"]))
    finest = values[-1]
    hs = [0.006, 0.004, 0.003]
    errors = [abs(value - finest) for value in values[:-1]]
    uncertainty = {
        "finest_grid_h": 0.002,
        "remaining_uncertainty": float(abs(finest - rise)),
    }
    return hs, errors, uncertainty


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    sandbox_h, sandbox_err, sandbox_unc = sandbox_grid()
    cable_h, cable_err, cable_unc = cable_layered_resistance()
    runaway_h, runaway_err, runaway_unc = runaway_conductor_resistance()
    entries = [
        entry(
            "elliptic_manufactured_variable_k", 2.0, *elliptic_manufactured(),
            "smooth manufactured solution with variable conductivity",
        ),
        entry(
            "elliptic_laplace_rectangle_fourier", 2.0,
            *elliptic_laplace_rectangle(),
            "single Fourier sine mode; slightly pre-asymptotic on the coarse tested grids",
        ),
        entry(
            "elliptic_radial_annulus_poisson", 2.0,
            *elliptic_radial_annulus(),
            "radial finite volume with logarithmic face resistance",
        ),
        entry(
            "parabolic_1d_mode_crank_nicolson", 2.0,
            *parabolic_mode_1d(),
            "separated mode decay, dt proportional to dx",
        ),
        entry(
            "parabolic_2d_mode_crank_nicolson", 2.0,
            *parabolic_mode_2d(),
            "two-dimensional sine mode decay; small pre-asymptotic time error on the coarse grids",
        ),
        entry(
            "parabolic_erfc_similarity", 2.0, *parabolic_erfc(),
            "semi-infinite half space with sudden surface temperature",
        ),
        entry(
            "parabolic_periodic_surface", 2.0, *parabolic_periodic(),
            "damped thermal wave with phase lag",
        ),
        entry(
            "hyperbolic_leapfrog_wave", 2.0, *hyperbolic_leapfrog(),
            "leapfrog against d'Alembert at Courant number 0.5",
        ),
        entry(
            "membrane_radial_eigenvalue", 2.0, *membrane_eigenvalue(),
            "first zero of J_0 from radial finite differences",
        ),
        entry(
            "beam_clamped_free_root", 2.0, *beam_root(),
            "first clamped-free root from fourth-difference stencil",
        ),
        entry(
            "plate_two_poisson_solves", 2.0, *plate_two_poisson(),
            "simply supported square plate centre coefficient",
        ),
        entry(
            "green_point_half_plane", 2.0, *green_point_half_plane(),
            "point source with image and exact outer Dirichlet values",
        ),
        entry(
            "green_line_source_exponential_integral", 2.0,
            *green_line_source(),
            "cell-centred radial heat equation with a source in the origin cell; "
            "observed order is below two because the source is regularised in "
            "the first cell and the radial cell-centred operator has a weak "
            "pre-asymptotic term near r=0",
        ),
        entry(
            "cable_field_point_source", 2.0, *cable_field(),
            "cable source regularised in a small disk; RMS error on an annulus",
        ),
        no_order_entry(
            "sandbox_grid_refinement", sandbox_h, sandbox_err,
            finest_grid_h=sandbox_unc["finest_grid_h"],
            remaining_uncertainty=sandbox_unc["remaining_uncertainty"],
            uncertainty_unit="K",
            note=(
                "difference to the finest grid, no clean order; the remaining "
                "uncertainty is the production-grid sensor difference from the "
                "h = 1.5 mm reference grid"
            ),
        ),
        entry(
            "soil_half_space_erfc", 2.0, *soil_half_space(),
            "1D soil solver driven by a constant surface temperature against "
            "the erfc similarity solution",
        ),
        no_order_entry(
            "cable_layered_steady_resistance", cable_h, cable_err,
            finest_grid_h=cable_unc["finest_grid_h"],
            remaining_uncertainty=cable_unc["remaining_uncertainty"],
            uncertainty_unit="K m/W",
            note=(
                "difference to the finest grid, no clean order; the remaining "
                "uncertainty is the finest-grid gap to the analytic layered "
                "plus bipolar resistance"
            ),
        ),
        no_order_entry(
            "runaway_conductor_resistance_pde", runaway_h, runaway_err,
            finest_grid_h=runaway_unc["finest_grid_h"],
            remaining_uncertainty=runaway_unc["remaining_uncertainty"],
            uncertainty_unit="K",
            note=(
                "difference to the finest grid, no clean order; the remaining "
                "uncertainty is the finest-grid temperature gap to the lumped "
                "closed form"
            ),
        ),
    ]
    payload = {
        "description": "Error against grid spacing for every numerical solver; "
        "observed order is the least-squares slope of log(error) versus log(h).",
        "entries": entries,
    }
    (RESULTS / "convergence.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    titles = {
        "elliptic_manufactured_variable_k": "Elliptic manufactured variable conductivity",
        "elliptic_laplace_rectangle_fourier": "Elliptic Laplace rectangle (Fourier)",
        "elliptic_radial_annulus_poisson": "Elliptic radial annulus Poisson",
        "parabolic_1d_mode_crank_nicolson": "Parabolic 1D mode (Crank-Nicolson)",
        "parabolic_2d_mode_crank_nicolson": "Parabolic 2D mode (Crank-Nicolson)",
        "parabolic_erfc_similarity": "Parabolic erfc similarity",
        "parabolic_periodic_surface": "Parabolic periodic surface wave",
        "hyperbolic_leapfrog_wave": "Hyperbolic leapfrog wave",
        "membrane_radial_eigenvalue": "Membrane radial eigenvalue",
        "beam_clamped_free_root": "Beam clamped-free root",
        "plate_two_poisson_solves": "Plate by two Poisson solves",
        "green_point_half_plane": "Green point source half plane",
        "green_line_source_exponential_integral": "Green line source exponential integral",
        "cable_field_point_source": "Cable field point source",
        "sandbox_grid_refinement": "Sand box grid refinement",
        "soil_half_space_erfc": "Soil half-space erfc",
        "cable_layered_steady_resistance": "Cable layered steady resistance",
        "runaway_conductor_resistance_pde": "Runaway conductor resistance PDE",
    }
    n_panels = len(entries)
    n_cols = 4
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16.5, 4.4 * n_rows))
    flat_axes = np.atleast_1d(axes).ravel()
    for idx, item in enumerate(entries):
        ax = flat_axes[idx]
        h = np.array(item["h"])
        err = np.array(item["error"])
        has_order = bool(item.get("order_fit", True))
        color = "#D55E00" if item["below_expected"] else "#0072B2"
        ax.loglog(h, err, "o-", color=color, lw=1.5, ms=6)
        if has_order:
            h_line = np.array([h.min(), h.max()])
            ax.loglog(
                h_line, item["fit_prefactor"] * h_line ** item["observed_order"],
                color="black", ls="--", lw=1.1,
            )
        title = titles.get(item["name"], item["name"].replace("_", " "))
        if has_order:
            order_word = ("first" if abs(item["expected_order"] - 1.0) < 0.05
                          else "second")
            ax.set_title(
                f"{title}\nobserved {item['observed_order']:.2f}, expected "
                f"{item['expected_order']:.0f} ({order_word} order)",
                fontsize=9.8,
            )
        else:
            ax.set_title(
                f"{title}\ndifference to the finest grid, no clean order\n"
                f"remaining uncertainty "
                f"{item['remaining_uncertainty']:.3g} "
                f"{item['remaining_uncertainty_unit']}",
                fontsize=9.2,
            )
        ax.set_xlabel("grid spacing h", fontsize=9.5)
        ax.set_ylabel("difference to finest grid" if not has_order else "error",
                      fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        # At most two explicit h ticks and no minor tick labels.
        x_ticks = [float(h.min()), float(h.max())]
        if x_ticks[0] == x_ticks[1]:
            x_ticks = [x_ticks[0]]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{v:.4g}" for v in x_ticks])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_minor_locator(plt.NullLocator())
        errors = np.asarray(item["error"], dtype=float)
        y_ticks = [float(errors.min()), float(errors.max())]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{v:.1e}" for v in y_ticks])
        ax.grid(alpha=0.25, which="major", lw=0.45)
    for ax in flat_axes[len(entries):]:
        ax.axis("off")
    fig.suptitle(
        "Error against grid spacing for every solver (least-squares order; "
        "irregular cut-cell cases are difference to the finest grid)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(DOCS / "img" / "convergence.png", bbox_inches="tight")
    plt.close(fig)

    for item in entries:
        if item.get("order_fit", True):
            print(
                f"{item['name']}: observed {item['observed_order']:.3f}, "
                f"expected {item['expected_order']:.1f}"
                + (" [below expected]" if item["below_expected"] else "")
            )
        else:
            print(
                f"{item['name']}: difference to finest grid, no clean order; "
                f"remaining uncertainty {item['remaining_uncertainty']:.3g} "
                f"{item['remaining_uncertainty_unit']}"
            )


if __name__ == "__main__":
    main()
