"""Nonlinear steady cable heating: conductor resistance and drying soil.

Two illustrative effects are treated on the steady finite-volume operator:

1. Conductor resistance grows linearly with temperature,
   ``R = R20 (1 + alpha (T - 20))``.  Above a critical current the steady
   balance has no finite solution; this happens far above the insulation
   temperature limit.
2. Soil conductivity drops in a two-zone model above a critical soil
   temperature.  A radial comparison uses the exact Kirchhoff transform with
   isothermal surfaces; hysteresis is deliberately not modelled.

All cable data are illustrative and are defined in
:data:`pdelab.cable_transient.ILLUSTRATIVE_CABLE`.  No plotting or file
access is done here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize, sparse
from scipy.sparse.linalg import spsolve

from . import cable, elliptic
from .cable_transient import (
    ILLUSTRATIVE_CABLE,
    CableGrid,
    _cable_system,
    analytic_internal_resistance,
)


def conductor_resistance_ohm_per_m(temperature_c: float | np.ndarray) -> Any:
    """Linear conductor resistance ``R20 (1 + alpha (T - 20))``."""
    data = ILLUSTRATIVE_CABLE
    factor = (
        1.0
        + float(data["conductor_alpha_per_k"])
        * (np.asarray(temperature_c, dtype=float) - 20.0)
    )
    return float(data["conductor_r20_ohm_per_m"]) * factor


def _soil_conductivity_field(
    grid: CableGrid, soil_conductivity: float | np.ndarray
) -> np.ndarray:
    data = ILLUSTRATIVE_CABLE
    f = grid.fractions
    k_soil = np.broadcast_to(
        np.asarray(soil_conductivity, dtype=float), f["soil"].shape
    )
    return 1.0 / (
        f["conductor"] / data["conductor_conductivity_w_per_m_k"]
        + f["insulation"] / data["insulation_conductivity_w_per_m_k"]
        + f["sheath"] / data["sheath_conductivity_w_per_m_k"]
        + f["soil"] / k_soil
    )


def _system_for_conductivity(grid: CableGrid, conductivity: np.ndarray):
    bc = {
        "top": ("dirichlet", 0.0),
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
    }
    return elliptic.build_cartesian_system(
        grid.x_faces, grid.y_faces, conductivity, 0.0, bc
    )


def _conductor_weights(grid: CableGrid) -> np.ndarray:
    w = (grid.fractions["conductor"] * grid.volume).ravel()
    total = float(w.sum())
    return w / total


def solve_steady_resistance_pde(
    grid: CableGrid,
    current_a: float,
    *,
    matrix: sparse.csr_matrix | None = None,
    conductor_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve the steady PDE with local ``R(T)`` in the conductor.

    The source in each conductor cell is proportional to its conductor area
    fraction and to ``1 + alpha (T - 20)`` evaluated at that cell's cell
    temperature.  Because this dependence is linear, one sparse solve gives
    the nonlinear steady state exactly for each current.
    """
    if current_a < 0:
        raise ValueError("current must be non-negative")
    data = ILLUSTRATIVE_CABLE
    if matrix is None:
        system = _cable_system(grid)
        matrix = system.matrix.tocsc()
    if conductor_weights is None:
        conductor_weights = _conductor_weights(grid)
    r20 = float(data["conductor_r20_ohm_per_m"])
    alpha = float(data["conductor_alpha_per_k"])
    # w_i has units of area fraction times area / total conductor area so
    # sum(w_i) = 1.  The source vector is q_i = I^2 R20 w_i (1 + alpha T_i)
    # when the ground ambient equals the 20 °C resistance reference.
    g = float(current_a) ** 2 * r20
    diag_extra = g * alpha * conductor_weights
    # T is the rise above the 20 °C ground ambient, so
    # R = R20 (1 + alpha T) and (A - g alpha D) T = g w.
    shifted = (matrix - sparse.diags(diag_extra)).tocsc()
    rhs = g * conductor_weights
    field = np.asarray(spsolve(shifted, rhs), dtype=float)
    field_2d = field.reshape(len(grid.x), len(grid.y))
    conductor_temp_rise = float(np.sum(conductor_weights * field))
    conductor_temp_c = conductor_temp_rise + 20.0
    return {
        "current_a": float(current_a),
        "conductor_temperature_c": conductor_temp_c,
        "conductor_temperature_rise_k": conductor_temp_rise,
        "field_c": field_2d,
        "min_field_c": float(np.min(field_2d)) if field_2d.size else float("nan"),
        "steady_exists": bool(np.all(np.isfinite(field)) and
                              conductor_temp_rise > 0.0 and
                              np.min(field_2d) > -1e-9),
    }


def critical_current_pde(
    grid: CableGrid,
    *,
    matrix: sparse.csr_matrix | None = None,
    conductor_weights: np.ndarray | None = None,
    bracket_factor: tuple[float, float] = (0.3, 3.0),
) -> dict[str, Any]:
    """Find the critical current where the steady PDE loses its solution.

    The linear system ``(A - g alpha D) T = g (1 - 20 alpha) w`` becomes
    singular at ``g = g_c``.  The scalar ``1 / T_conductor`` crosses zero
    linearly there, which is a smooth root to bracket and solve.
    """
    data = ILLUSTRATIVE_CABLE
    if matrix is None:
        matrix = _cable_system(grid).matrix.tocsc()
    if conductor_weights is None:
        conductor_weights = _conductor_weights(grid)
    r20 = float(data["conductor_r20_ohm_per_m"])
    alpha = float(data["conductor_alpha_per_k"])
    # Linear response gives a good initial scale for the bracket.
    steady = solve_steady_resistance_pde(grid, 1.0, matrix=matrix,
                                         conductor_weights=conductor_weights)
    # T(1 A) is approximately S * R20 to first order; use it only for bracketing.
    phi = sparse.diags(conductor_weights)
    # T(1 A) = R20 * S; the critical g = I^2 R20 is about R20 / (alpha S).
    t_one_amp = float(steady["conductor_temperature_rise_k"])
    guess_g = r20 / max(alpha * t_one_amp, 1e-16)
    # Directly bracket using the sign of the conductor temperature rise.
    def value_at_g(g: float) -> float:
        shifted = (matrix - g * alpha * phi).tocsc()
        rhs = g * conductor_weights
        field = np.asarray(spsolve(shifted, rhs), dtype=float)
        t_cond = float(np.sum(conductor_weights * field))
        return t_cond

    g_low = guess_g * bracket_factor[0]
    g_high = guess_g * bracket_factor[1]
    # Expand until the solution flips sign or becomes non-positive.
    for _ in range(12):
        if value_at_g(g_low) <= 0.0:
            g_low *= 0.25
        elif value_at_g(g_high) > 0.0:
            g_high *= 2.0
        else:
            break
    else:
        raise RuntimeError("could not bracket the critical current")

    def reciprocal(g: float) -> float:
        t_cond = value_at_g(g)
        if t_cond == 0.0:
            return 0.0
        return 1.0 / t_cond

    g_crit = optimize.brentq(reciprocal, g_low, g_high, xtol=1e-12,
                             rtol=1e-10, maxiter=200)
    current_crit = float(np.sqrt(g_crit / r20))
    s_pde = float(steady["conductor_temperature_rise_k"]) / r20
    lumped_pde = float(np.sqrt(1.0 / (r20 * alpha * s_pde)))
    return {
        "g_critical_a2": float(g_crit),
        "critical_current_a": current_crit,
        "critical_current_from_lumped_pde_response_a": lumped_pde,
        "relative_difference": float((current_crit - lumped_pde) / lumped_pde),
        "g_bracket": [float(g_low), float(g_high)],
    }


def lumped_critical_current(total_resistance_k_m_per_w: float) -> dict[str, float]:
    """Hand-worked critical current ``sqrt(1/(R20 alpha S))``."""
    data = ILLUSTRATIVE_CABLE
    r20 = float(data["conductor_r20_ohm_per_m"])
    alpha = float(data["conductor_alpha_per_k"])
    product = r20 * alpha * float(total_resistance_k_m_per_w)
    if product <= 0:
        raise ValueError("resistance and temperature coefficient must be positive")
    return {
        "total_resistance_k_m_per_w": float(total_resistance_k_m_per_w),
        "r20_alpha_s": float(product),
        "critical_current_a": float(np.sqrt(1.0 / product)),
    }


# ---------------------------------------------------------------------------
# Drying soil: exact Kirchhoff transform and two-zone 2D model
# ---------------------------------------------------------------------------


def kirchhoff_profile_radial(
    r: np.ndarray,
    *,
    r_inner: float,
    r_outer: float,
    inner_temperature_c: float,
    outer_temperature_c: float,
    critical_temperature_c: float,
    k_moist_w_per_m_k: float,
    k_dry_w_per_m_k: float,
) -> dict[str, Any]:
    """Exact steady radial temperature in a two-zone cylindrical annulus.

    The soil conductivity is ``k_moist`` below the critical temperature and
    ``k_dry`` above it.  The Kirchhoff transform turns the radial equation
    into a logarithmic profile.  The returned dictionary includes the exact
    linear heat rate per unit length and the temperature at ``r``.
    """
    r = np.asarray(r, dtype=float)
    if not (0.0 < r_inner < r_outer):
        raise ValueError("need 0 < r_inner < r_outer")
    if k_moist_w_per_m_k <= 0 or k_dry_w_per_m_k <= 0:
        raise ValueError("conductivities must be positive")
    if inner_temperature_c < outer_temperature_c:
        raise ValueError("inner temperature must be at least outer temperature")
    t_c = float(critical_temperature_c)
    t_in = float(inner_temperature_c)
    t_out = float(outer_temperature_c)
    if t_out > t_c:
        raise ValueError("outer temperature above critical temperature: "
                         "use a uniform dry zone")

    def phi(temp: np.ndarray | float) -> np.ndarray | float:
        below = k_moist_w_per_m_k * (temp - t_out)
        if t_in <= t_c:
            return below
        above = k_moist_w_per_m_k * (t_c - t_out) + k_dry_w_per_m_k * (
            temp - t_c
        )
        return np.where(np.asarray(temp) > t_c, above, below)

    phi_in = float(phi(t_in))
    phi_out = 0.0
    heat_rate = (
        2.0 * np.pi * (phi_in - phi_out) / np.log(r_outer / r_inner)
    )
    if t_in > t_c:
        ln_interface_ratio = (
            k_dry_w_per_m_k * (t_in - t_c) * np.log(r_outer / r_inner) / phi_in
        )
        r_interface = r_inner * np.exp(ln_interface_ratio)
    else:
        r_interface = r_inner
    phi_r = phi_in - (heat_rate / (2.0 * np.pi)) * np.log(r / r_inner)
    # Invert the piecewise-linear Kirchhoff function.
    phi_c = k_moist_w_per_m_k * (t_c - t_out)
    temperature = np.where(
        phi_r > phi_c,
        t_c + (phi_r - phi_c) / k_dry_w_per_m_k,
        t_out + phi_r / k_moist_w_per_m_k,
    )
    temperature = np.where(r <= r_inner, t_in, temperature)
    temperature = np.where(r >= r_outer, t_out, temperature)
    return {
        "heat_rate_w_per_m": float(heat_rate),
        "interface_radius_m": float(r_interface),
        "temperature_c": np.asarray(temperature, dtype=float),
        "phi_inner": float(phi_in),
    }


def drying_radial_profile(
    *,
    r_inner: float = 0.025,
    r_outer: float = 1.0,
    inner_temperature_c: float = 90.0,
    outer_temperature_c: float = 20.0,
    critical_temperature_c: float | None = None,
    k_moist: float | None = None,
    k_dry: float | None = None,
    n_cells: int = 200,
) -> dict[str, Any]:
    """Numerical and exact two-zone radial profiles in a cylindrical annulus."""
    data = ILLUSTRATIVE_CABLE
    t_c = float(data["soil_critical_temperature_c"]
                if critical_temperature_c is None else critical_temperature_c)
    k_m = float(data["soil_conductivity_w_per_m_k"]
                if k_moist is None else k_moist)
    k_d = float(k_m * data["dry_soil_conductivity_factor"]
                if k_dry is None else k_dry)
    faces = elliptic.radial_faces(r_inner, r_outer, n_cells)
    r_centres = 0.5 * (faces[:-1] + faces[1:])
    exact = kirchhoff_profile_radial(
        r_centres,
        r_inner=r_inner, r_outer=r_outer,
        inner_temperature_c=inner_temperature_c,
        outer_temperature_c=outer_temperature_c,
        critical_temperature_c=t_c,
        k_moist_w_per_m_k=k_m, k_dry_w_per_m_k=k_d,
    )
    bc = {"inner": ("dirichlet", inner_temperature_c),
          "outer": ("dirichlet", outer_temperature_c)}
    t = np.full(n_cells, 0.5 * (inner_temperature_c + outer_temperature_c))
    iterations = 0
    for iteration in range(300):
        iterations = iteration + 1
        k_field = np.where(t > t_c, k_d, k_m)
        t_new = elliptic.solve_radial(faces, k_field, 0.0, bc)
        change = float(np.max(np.abs(t_new - t)))
        if change < 1e-10:
            t = t_new
            break
        t = 0.5 * t_new + 0.5 * t
    else:
        raise RuntimeError("drying radial iteration did not converge")
    k_field = np.where(t > t_c, k_d, k_m)
    norm = (
        2.0 * np.pi * k_field[-1] * (t[-1] - outer_temperature_c)
        / np.log(r_outer / r_centres[-1])
    )
    return {
        "r_m": r_centres,
        "numerical_temperature_c": t,
        "exact_temperature_c": exact["temperature_c"],
        "exact_heat_rate_w_per_m": exact["heat_rate_w_per_m"],
        "numerical_boundary_flux_w_per_m": float(abs(norm)),
        "interface_radius_m": exact["interface_radius_m"],
        "iterations": iterations,
        "n_cells": n_cells,
        "r_inner": r_inner,
        "r_outer": r_outer,
        "inner_temperature_c": inner_temperature_c,
        "outer_temperature_c": outer_temperature_c,
        "critical_temperature_c": t_c,
        "k_moist": k_m,
        "k_dry": k_d,
    }


def drying_kirchhoff_check(
    *,
    r_inner: float = 0.025,
    r_outer: float = 1.0,
    inner_temperature_c: float = 90.0,
    outer_temperature_c: float = 20.0,
    critical_temperature_c: float | None = None,
    k_moist: float | None = None,
    k_dry: float | None = None,
    n_cells: int = 200,
) -> dict[str, Any]:
    """Compare the radial two-zone finite-volume solve with the exact profile."""
    profile = drying_radial_profile(
        r_inner=r_inner, r_outer=r_outer,
        inner_temperature_c=inner_temperature_c,
        outer_temperature_c=outer_temperature_c,
        critical_temperature_c=critical_temperature_c,
        k_moist=k_moist, k_dry=k_dry, n_cells=n_cells,
    )
    error = float(np.max(np.abs(
        profile["numerical_temperature_c"] - profile["exact_temperature_c"]
    )))
    exact_q = float(profile["exact_heat_rate_w_per_m"])
    num_q = float(profile["numerical_boundary_flux_w_per_m"])
    return {
        "n_cells": int(profile["n_cells"]),
        "max_temperature_error_k": error,
        "exact_heat_rate_w_per_m": exact_q,
        "numerical_boundary_flux_w_per_m": num_q,
        "flux_relative_error": float(abs(num_q - exact_q) / exact_q),
        "interface_radius_m": float(profile["interface_radius_m"]),
        "iterations": int(profile["iterations"]),
    }


def _drying_conductivity_and_source(
    grid: CableGrid,
    field_rise_c: np.ndarray,
    current_a: float,
    *,
    include_resistance: bool,
) -> tuple[np.ndarray, np.ndarray]:
    data = ILLUSTRATIVE_CABLE
    t_abs = field_rise_c + 20.0
    k_soil = np.where(
        t_abs > float(data["soil_critical_temperature_c"]),
        float(data["soil_conductivity_w_per_m_k"])
        * float(data["dry_soil_conductivity_factor"]),
        float(data["soil_conductivity_w_per_m_k"]),
    )
    conductivity = _soil_conductivity_field(grid, k_soil)
    w = grid.fractions["conductor"] * grid.volume
    area = float(w.sum())
    resistance_factor = (
        1.0 + float(data["conductor_alpha_per_k"]) * field_rise_c
        if include_resistance else np.ones_like(field_rise_c)
    )
    source = (
        w * float(current_a) ** 2 * float(data["conductor_r20_ohm_per_m"])
        / area * resistance_factor
    )
    return conductivity, source


def solve_steady_drying_cable(
    grid: CableGrid,
    current_a: float,
    *,
    include_resistance: bool = True,
    initial_field_c: np.ndarray | None = None,
    max_iterations: int = 120,
    tolerance_k: float = 1e-4,
) -> dict[str, Any]:
    """Picard solve of the two-zone drying soil around the cable.

    A soil cell is dry when its absolute temperature exceeds the critical
    temperature.  Hysteresis is not modelled: cooling restores moist
    conductivity immediately.
    """
    bc = {
        "top": ("dirichlet", 0.0),
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
    }
    shape = (len(grid.x), len(grid.y))
    wc = grid.fractions["conductor"]
    if initial_field_c is None:
        # Start from an all-moist linear field at the same current.
        k0 = _soil_conductivity_field(
            grid, float(ILLUSTRATIVE_CABLE["soil_conductivity_w_per_m_k"])
        )
        sys0 = _system_for_conductivity(grid, k0)
        q0 = (
            current_a ** 2 * float(ILLUSTRATIVE_CABLE["conductor_r20_ohm_per_m"])
        )
        source0 = (
            wc * grid.volume / float(np.sum(wc * grid.volume))
        ) * q0
        field = np.asarray(
            spsolve(sys0.matrix, sys0.rhs(bc) + source0.ravel())
        ).reshape(shape)
    else:
        field = np.asarray(initial_field_c, dtype=float).reshape(shape).copy()
    conductor_weights = _conductor_weights(grid).reshape(shape)
    converged = False
    change = float("inf")
    for iteration in range(max_iterations):
        conductivity, source = _drying_conductivity_and_source(
            grid, field, current_a, include_resistance=include_resistance
        )
        system = _system_for_conductivity(grid, conductivity)
        new_field = np.asarray(
            spsolve(system.matrix, system.rhs(bc) + source.ravel())
        ).reshape(shape)
        change = float(np.max(np.abs(new_field - field)))
        field = 0.5 * new_field + 0.5 * field
        if change < tolerance_k and np.all(field >= -1e-8):
            converged = True
            break
    conductor_rise = float(np.sum(conductor_weights * field))
    t_abs = field + 20.0
    dry_cells = float(
        np.sum(grid.volume[(t_abs > float(ILLUSTRATIVE_CABLE[
            "soil_critical_temperature_c"])) & (grid.fractions["soil"] > 0.5)])
    )
    dry_area = float(
        np.sum(
            grid.fractions["soil"] * grid.volume *
            (t_abs > float(ILLUSTRATIVE_CABLE[
                "soil_critical_temperature_c"]))
        )
    )
    return {
        "current_a": float(current_a),
        "conductor_temperature_c": conductor_rise + 20.0,
        "conductor_temperature_rise_k": conductor_rise,
        "field_c": field,
        "iterations": int(iteration + 1),
        "converged": bool(converged),
        "last_change_k": float(change),
        "dry_area_m2": dry_area,
        "dry_cell_count": int(dry_cells),
        "hysteresis_modelled": False,
        "include_resistance": bool(include_resistance),
    }


def moist_rating_current(
    total_resistance_k_m_per_w: float,
    *,
    max_temperature_c: float = 90.0,
) -> float:
    """Steady current at the maximum temperature with fixed moist soil."""
    data = ILLUSTRATIVE_CABLE
    r20 = float(data["conductor_r20_ohm_per_m"])
    alpha = float(data["conductor_alpha_per_k"])
    rise = max_temperature_c - 20.0
    r_at_limit = r20 * (1.0 + alpha * rise)
    return float(np.sqrt(rise / (r_at_limit * total_resistance_k_m_per_w)))



def exact_drying_rating_buried(
    *,
    max_conductor_temperature_c: float | None = None,
    ground_temperature_c: float | None = None,
    critical_temperature_c: float | None = None,
    k_moist_w_per_m_k: float | None = None,
    k_dry_w_per_m_k: float | None = None,
    soil_resistivity_k_m_per_w: float | None = None,
) -> dict[str, Any]:
    """Exact Kirchhoff solution for the drying two-zone soil around a buried cable.

    The soil conductivity is ``k_moist`` below the critical temperature and
    ``k_dry`` above it.  With the Kirchhoff variable
    ``phi(T) = integral k(T) dT`` the soil equation is Laplace's equation, so
    the external resistance scales by ``v = k_moist / k_dry``.  With an
    isothermal cable surface the steady heat rate and rating are exact.
    """
    data = ILLUSTRATIVE_CABLE
    t_cond = float(
        data["maximum_conductor_temperature_c"]
        if max_conductor_temperature_c is None
        else max_conductor_temperature_c
    )
    t_ground = float(
        data["reference_ground_temperature_c"]
        if ground_temperature_c is None
        else ground_temperature_c
    )
    t_crit = float(
        data["soil_critical_temperature_c"]
        if critical_temperature_c is None
        else critical_temperature_c
    )
    k_moist = float(
        data["soil_conductivity_w_per_m_k"]
        if k_moist_w_per_m_k is None
        else k_moist_w_per_m_k
    )
    k_dry = float(
        k_moist * data["dry_soil_conductivity_factor"]
        if k_dry_w_per_m_k is None
        else k_dry_w_per_m_k
    )
    rho = float(
        data["soil_resistivity_k_m_per_w"]
        if soil_resistivity_k_m_per_w is None
        else soil_resistivity_k_m_per_w
    )
    if not (k_moist > 0 and k_dry > 0 and t_cond > t_ground):
        raise ValueError("invalid drying parameters")
    if t_crit > t_cond or t_crit < t_ground:
        raise ValueError("critical temperature must lie between ground and conductor")
    internal = float(analytic_internal_resistance()["total_internal_k_m_per_w"])
    external = float(cable.bipolar_thermal_resistance(
        rho, float(data["depth_m"]), 2.0 * float(data["sheath_outer_radius_m"])
    ))
    v = k_moist / k_dry
    # For uniform k_moist the external resistance at rho=1/k_moist equals
    # rho * external_at_rho_1; the Kirchhoff factor multiplies the soil part.
    geometric_resistance = external / rho if rho != 0 else external
    normalised_external = geometric_resistance / k_moist
    phi = k_moist * (t_crit - t_ground) + k_dry * (t_cond - t_crit)
    # Equivalent form used in the notes: (dt + (v-1) dcrit) / (S_int + v S_ext).
    delta_t = t_cond - t_ground
    delta_crit = max(t_crit - t_ground, 0.0)
    if t_cond <= t_crit:
        v = 1.0
        delta_crit = 0.0
    q = (delta_t + (v - 1.0) * delta_crit) / (
        internal + v * normalised_external
    )
    resistance = conductor_resistance_ohm_per_m(t_cond)
    current = float(np.sqrt(q / resistance))
    return {
        "soil_ratio_k_moist_over_k_dry": float(v),
        "internal_resistance_k_m_per_w": internal,
        "external_resistance_k_m_per_w": normalised_external,
        "effective_total_resistance_k_m_per_w": float(
            internal + v * normalised_external
        ),
        "kirchhoff_inner_value_w_per_m": float(phi),
        "heat_rate_w_per_m": float(q),
        "conductor_resistance_ohm_per_m": float(resistance),
        "rating_current_a": current,
        "isothermal_surface": True,
        "hysteresis_modelled": False,
    }

