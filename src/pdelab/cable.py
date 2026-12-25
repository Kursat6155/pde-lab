"""Buried cable thermal resistance and the three-heater sand box benchmark.

The conduction solver lives in :mod:`pdelab.elliptic`; this module only
provides the physical geometry, the exact bipolar reference solution and the
sand box case helpers.  No plotting or file access is done here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize
from scipy.sparse.linalg import spsolve

from . import elliptic

# ---------------------------------------------------------------------------
# Exact external thermal resistance of one buried cable
# ---------------------------------------------------------------------------


def bipolar_thermal_resistance(
    resistivity: float, depth: float, diameter: float
) -> float:
    """Exact external thermal resistance of an isothermal buried cable.

    Uses bipolar coordinates: ``rho / (2 pi) arccosh(2 L / D_e)``.  ``depth``
    is measured from the soil surface to the cable axis.
    """
    if resistivity <= 0 or depth <= 0 or diameter <= 0:
        raise ValueError("resistivity, depth and diameter must be positive")
    u = 2.0 * depth / diameter
    if u < 1.0:
        raise ValueError("cable must lie below the surface (2 L / D_e >= 1)")
    return resistivity / (2.0 * np.pi) * np.arccosh(u)


def line_source_thermal_resistance(
    resistivity: float, depth: float, diameter: float
) -> float:
    """Common approximation ``rho / (2 pi) ln(2 u)`` with ``u = 2L/D_e``."""
    if resistivity <= 0 or depth <= 0 or diameter <= 0:
        raise ValueError("resistivity, depth and diameter must be positive")
    u = 2.0 * depth / diameter
    return resistivity / (2.0 * np.pi) * np.log(2.0 * u)


def _geometric_axis(
    start: float, stop: float, fine_lo: float, fine_hi: float,
    h_fine: float, growth: float = 1.10,
) -> np.ndarray:
    """Tensor-grid axis with uniform fine cells in [fine_lo, fine_hi].

    Outside the fine interval the spacing grows geometrically until the ends
    of the domain.  This keeps the cell count moderate when the outer box is
    very large.
    """
    if not (start < fine_lo < fine_hi < stop):
        fine_lo = max(start, min(stop - 1e-12, fine_lo))
        fine_hi = max(fine_lo + 1e-12, min(stop, fine_hi))
    nf = max(1, int(np.ceil((fine_hi - fine_lo) / h_fine)))
    fine = np.linspace(fine_lo, fine_hi, nf + 1)
    left: list[float] = []
    x = fine_lo
    step = h_fine
    while x - step > start:
        x -= step
        left.append(x)
        step *= growth
    right: list[float] = []
    x = fine_hi
    step = h_fine
    while x + step < stop:
        x += step
        right.append(x)
        step *= growth
    pts = np.concatenate([[start], np.array(sorted(left)), fine,
                          np.array(sorted(right)), [stop]])
    pts = np.unique(pts)
    pts = pts[(pts >= start) & (pts <= stop)]
    pts[0] = start
    pts[-1] = stop
    if np.any(np.diff(pts) <= 0):
        raise ValueError("grid construction failed")
    return pts


def circle_area_fractions(
    x_faces: np.ndarray,
    y_faces: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    n_sub: int = 8,
) -> np.ndarray:
    """Area fraction of each Cartesian cell inside a circle.

    The circle is sampled with an ``n_sub`` by ``n_sub`` grid of points in
    every cell that can intersect its bounding box.  This gives sub-cell
    area fractions for cut cells instead of a whole-cell mask.
    """
    xf = np.asarray(x_faces, dtype=float)
    yf = np.asarray(y_faces, dtype=float)
    if n_sub < 1:
        raise ValueError("n_sub must be positive")
    nx, ny = len(xf) - 1, len(yf) - 1
    frac = np.zeros((nx, ny), dtype=float)
    if radius <= 0.0:
        return frac
    ix0 = max(0, int(np.searchsorted(xf, cx - radius, side="right")) - 1)
    ix1 = min(nx, int(np.searchsorted(xf, cx + radius, side="left")))
    iy0 = max(0, int(np.searchsorted(yf, cy - radius, side="right")) - 1)
    iy1 = min(ny, int(np.searchsorted(yf, cy + radius, side="left")))
    if ix0 >= ix1 or iy0 >= iy1:
        return frac
    dx = xf[ix0 + 1 : ix1 + 1] - xf[ix0:ix1]
    dy = yf[iy0 + 1 : iy1 + 1] - yf[iy0:iy1]
    offsets = (np.arange(n_sub, dtype=float) + 0.5) / n_sub
    r2 = radius * radius
    block = frac[ix0:ix1, iy0:iy1]
    for ox in offsets:
        xp = xf[ix0:ix1] + dx * ox
        xx = (xp - cx) ** 2
        for oy in offsets:
            yp = yf[iy0:iy1] + dy * oy
            inside = xx[:, None] + (yp - cy)[None, :] ** 2 <= r2
            block += inside
    block /= float(n_sub * n_sub)
    return frac


def solve_buried_cable(
    *,
    resistivity: float = 1.0,
    depth: float = 0.8,
    diameter: float = 0.1,
    box_width: float | None = None,
    box_depth: float | None = None,
    h_fine: float = 0.0025,
    growth: float = 1.10,
    n_angles: int = 128,
    cable_conductivity: float | None = None,
    n_sub: int = 8,
) -> dict[str, Any]:
    """Solve the two-dimensional buried-cable problem on a stretched grid.

    The cable axis is at ``(0, -depth)`` below a Dirichlet ground surface
    ``y = 0``.  The outer box boundaries are also held at zero, approximating
    the far field.  With ``cable_conductivity=None`` heat is introduced
    uniformly in a small disk inside the cable radius on a uniform soil grid;
    the mean temperature on the circle of radius ``D/2`` divided by unit
    linear power then approaches the line-source approximation ``ln(2u)``.
    If ``cable_conductivity`` is given, the full cable disk ``r <= D/2`` has
    that conductivity and receives the unit linear power, which is the
    high-conductivity (isothermal-surface) limit; its resistance tends to the
    exact bipolar value.
    """
    if resistivity <= 0 or depth <= 0 or diameter <= 0 or h_fine <= 0:
        raise ValueError("invalid cable parameters")
    if cable_conductivity is not None and cable_conductivity <= 0:
        raise ValueError("cable conductivity must be positive")
    radius = 0.5 * diameter
    width = 64.0 * depth if box_width is None else float(box_width)
    total_depth = 40.0 * depth if box_depth is None else float(box_depth)
    if width <= 2.0 * radius or total_depth <= depth + radius:
        raise ValueError("box must contain the cable")
    half_fine = max(2.5 * radius, 4.0 * h_fine)
    xf = _geometric_axis(
        -0.5 * width, 0.5 * width, -half_fine, half_fine, h_fine, growth
    )
    yf = _geometric_axis(
        -total_depth, 0.0, -depth - half_fine, -depth + half_fine,
        h_fine, growth,
    )
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    dx = np.diff(xf)
    dy = np.diff(yf)
    volume = dx[:, None] * dy[None, :]
    k_soil = 1.0 / resistivity
    if cable_conductivity is None:
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        r = np.hypot(X, Y + depth)
        source_radius = 0.5 * radius
        mask = r <= source_radius
        if not np.any(mask):
            flat = np.argmin(r)
            i, j = np.unravel_index(flat, r.shape)
            mask = np.zeros_like(r, dtype=bool)
            mask[i, j] = True
        source = np.zeros_like(volume)
        source[mask] = 1.0 / volume[mask].sum()
        k_arr: Any = k_soil
    else:
        frac = circle_area_fractions(
            xf, yf, 0.0, -depth, radius, n_sub=n_sub
        )
        if not np.any(frac > 0.0):
            raise ValueError("grid does not resolve the cable disk")
        k_arr = k_soil * (1.0 - frac) + cable_conductivity * frac
        source = frac / float(np.sum(frac * volume))
    bc = {
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
        "top": ("dirichlet", 0.0),
    }
    system = elliptic.build_cartesian_system(xf, yf, k_arr, source, bc)
    T = np.asarray(spsolve(system.matrix, system.rhs(bc))).reshape(
        len(xc), len(yc)
    )
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    x_eval = radius * np.cos(theta)
    y_eval = -depth + radius * np.sin(theta)
    vals = interpolate_points(X_coords=xc, Y_coords=yc, values=T,
                              x_points=x_eval, y_points=y_eval)
    resistance = float(np.mean(vals))
    return {
        "resistance": resistance,
        "exact": bipolar_thermal_resistance(resistivity, depth, diameter),
        "approximation": line_source_thermal_resistance(
            resistivity, depth, diameter
        ),
        "box_width": width,
        "box_depth": total_depth,
        "h_fine": h_fine,
        "n_cells": int(len(xc) * len(yc)),
        "cable_conductivity": cable_conductivity,
        "x_faces": xf,
        "y_faces": yf,
        "temperature": T,
    }


def interpolate_points(
    *,
    X_coords: np.ndarray,
    Y_coords: np.ndarray,
    values: np.ndarray,
    x_points: np.ndarray | float,
    y_points: np.ndarray | float,
) -> np.ndarray:
    """Bilinear interpolation on cell-centred tensor grid coordinates."""
    x = np.atleast_1d(np.asarray(x_points, dtype=float))
    y = np.atleast_1d(np.asarray(y_points, dtype=float))
    x, y = np.broadcast_arrays(x, y)
    x = x.ravel()
    y = y.ravel()
    xc = np.asarray(X_coords, dtype=float)
    yc = np.asarray(Y_coords, dtype=float)
    i = np.clip(np.searchsorted(xc, x) - 1, 0, len(xc) - 2)
    j = np.clip(np.searchsorted(yc, y) - 1, 0, len(yc) - 2)
    tx = (x - xc[i]) / (xc[i + 1] - xc[i])
    ty = (y - yc[j]) / (yc[j + 1] - yc[j])
    result = (
        (1 - tx) * (1 - ty) * values[i, j]
        + tx * (1 - ty) * values[i + 1, j]
        + (1 - tx) * ty * values[i, j + 1]
        + tx * ty * values[i + 1, j + 1]
    )
    shape = np.broadcast(x_points, y_points).shape
    if shape == ():
        return float(result[0])
    return result.reshape(shape)


# ---------------------------------------------------------------------------
# Sand box experiment
# ---------------------------------------------------------------------------

SANDBOX_INPUTS = {
    "width_m": 1.53,
    "surface_y_m": 1.50,
    "bottom_y_m": 0.0,
    "heater_x_m": (0.45, 0.75, 1.05),
    "heater_y_m": 0.90,
    "heater_radius_m": 0.045,
    "core_area_m2": 3.8e-4,
    "k_aluminium": 200.0,
    "k_glass": 0.17,
    "k_sand": 0.3,
    "power_per_heater_w_per_m": 20.0,
    "surface_film_w_per_m2_k": 10.0,
    "ambients_c": (40.0, 3.9),
    "box_width_figure_m": 1.56,
    "heater_length_m": 0.80,
    "winding_length_m": 0.578,
    "box_axial_depth_m": 1.06,
    "stated_sand_volume_m3": 1.38,
    "implied_fill_depth_m": 1.38 / (1.56 * 1.06),
}


@dataclass
class SandboxGrid:
    """Stretched tensor grid and material fractions for the sand box."""

    x_faces: np.ndarray
    y_faces: np.ndarray
    x: np.ndarray
    y: np.ndarray
    volume: np.ndarray
    sand_fraction: np.ndarray
    glass_fraction: np.ndarray
    aluminium_fraction: np.ndarray
    source: np.ndarray
    width: float
    bottom: float
    surface: float
    heater_x: tuple[float, ...]
    heater_y: float
    n_cells: int
    h_fine: float
    h_coarse: float
    k_glass: float = 0.17
    k_aluminium: float = 200.0


def _axis_with_refined_bands(
    start: float, stop: float, bands: tuple[tuple[float, float], ...],
    h_fine: float, h_coarse: float,
) -> np.ndarray:
    cuts = [start, stop]
    for lo, hi in bands:
        cuts.extend([max(start, lo), min(stop, hi)])
    cuts = sorted(set(cuts))
    points: list[float] = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (c0 + c1)
        fine = any(lo <= mid <= hi for lo, hi in bands)
        h = h_fine if fine else h_coarse
        n = max(1, int(np.ceil((c1 - c0) / h)))
        points.extend(np.linspace(c0, c1, n, endpoint=False))
    points.append(stop)
    arr = np.array(points)
    if np.any(np.diff(arr) <= 0):
        arr = np.unique(arr)
    return arr


def build_sandbox_grid(
    *,
    h_fine: float = 0.003,
    h_coarse: float = 0.03,
    width: float = 1.53,
    bottom: float = 0.0,
    surface: float = 1.50,
    heater_x: tuple[float, ...] = (0.45, 0.75, 1.05),
    heater_y: float = 0.90,
    heater_radius: float = 0.045,
    core_area: float = 3.8e-4,
    k_sand: float = 0.3,
    k_glass: float = 0.17,
    k_aluminium: float = 200.0,
    power_per_heater: float = 20.0,
    n_sub: int = 8,
) -> SandboxGrid:
    """Build the stretched grid, material area fractions and heater source.

    Circular heater layers are represented by sub-cell area fractions in every
    cut cell.  The conductivity is the area-weighted mixture of the cell and
    the source is distributed in proportion to the aluminium core fraction.
    """
    if width <= 0 or surface <= bottom or h_fine <= 0 or h_coarse <= 0:
        raise ValueError("invalid sand box grid parameters")
    x_bands = ((min(heater_x) - 0.17, max(heater_x) + 0.17),)
    y_bands = ((heater_y - 0.08, heater_y + 0.22), (surface - 0.05, surface))
    xf = _axis_with_refined_bands(0.0, width, x_bands, h_fine, h_coarse)
    yf = _axis_with_refined_bands(bottom, surface, y_bands, h_fine, h_coarse)
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    dx = np.diff(xf)
    dy = np.diff(yf)
    volume = dx[:, None] * dy[None, :]
    shape = (len(xc), len(yc))
    aluminium = np.zeros(shape, dtype=float)
    glass = np.zeros(shape, dtype=float)
    source = np.zeros(shape, dtype=float)
    core_radius = np.sqrt(core_area / np.pi)
    for x0 in heater_x:
        f_core = circle_area_fractions(
            xf, yf, x0, heater_y, core_radius, n_sub=n_sub
        )
        f_outer = circle_area_fractions(
            xf, yf, x0, heater_y, heater_radius, n_sub=n_sub
        )
        if not np.any(f_core > 0.0):
            raise ValueError("grid does not resolve a heater core")
        aluminium += f_core
        glass += np.clip(f_outer - f_core, 0.0, None)
        core_weight = float(np.sum(f_core * volume))
        source += power_per_heater * f_core / core_weight
    sand = np.clip(1.0 - aluminium - glass, 0.0, 1.0)
    return SandboxGrid(
        x_faces=xf, y_faces=yf, x=xc, y=yc, volume=volume,
        sand_fraction=sand, glass_fraction=glass,
        aluminium_fraction=aluminium, source=source,
        width=width, bottom=bottom, surface=surface,
        heater_x=tuple(heater_x), heater_y=heater_y,
        n_cells=int(shape[0] * shape[1]), h_fine=h_fine,
        h_coarse=h_coarse, k_glass=k_glass, k_aluminium=k_aluminium,
    )


def sandbox_conductivity(grid: SandboxGrid, k_sand: float = 0.3) -> np.ndarray:
    """Area-fraction weighted conductivity field."""
    if k_sand <= 0:
        raise ValueError("sand conductivity must be positive")
    return (
        grid.sand_fraction * k_sand
        + grid.glass_fraction * grid.k_glass
        + grid.aluminium_fraction * grid.k_aluminium
    )


def solve_sandbox_temperature(
    grid: SandboxGrid,
    *,
    ambient_c: float,
    boundary: str = "sides_ambient",
    k_sand: float = 0.3,
    surface_film: float = 10.0,
    wall_h: float | None = None,
    power_scale: float = 1.0,
) -> np.ndarray:
    """Solve the steady sand box temperature field.

    ``boundary`` is ``"insulated"`` (sides and bottom zero flux),
    ``"sides_ambient"`` (sides held at ambient, bottom insulated) or
    ``"sides_robin"`` (sides with heat-transfer coefficient ``wall_h``,
    bottom insulated).
    """
    if boundary not in ("insulated", "sides_ambient", "sides_robin"):
        raise ValueError("unknown boundary mode")
    k = sandbox_conductivity(grid, k_sand)
    bc: dict[str, Any] = {
        "top": ("robin", (surface_film, ambient_c)),
        "bottom": ("neumann", 0.0),
    }
    if boundary == "sides_ambient":
        bc["left"] = ("dirichlet", ambient_c)
        bc["right"] = ("dirichlet", ambient_c)
    elif boundary == "sides_robin":
        if wall_h is None:
            raise ValueError("wall_h is required for sides_robin")
        bc["left"] = ("robin", (wall_h, ambient_c))
        bc["right"] = ("robin", (wall_h, ambient_c))
    source = grid.source * power_scale
    system = elliptic.build_cartesian_system(
        grid.x_faces, grid.y_faces, k, source, bc
    )
    return np.asarray(spsolve(system.matrix, system.rhs(bc))).reshape(
        len(grid.x), len(grid.y)
    )


def predict_sandbox_rows(
    grid: SandboxGrid,
    temperature: np.ndarray,
    rows: list[dict],
    ambient_c: float,
) -> np.ndarray:
    """Model temperature at the measurement locations for one ambient."""
    selected = [
        row for row in rows
        if row["use"] and abs(row["ambient_c"] - ambient_c) < 1e-6
    ]
    xs = np.array([row["x_mm"] / 1000.0 for row in selected])
    ys = np.array([row["y_mm"] / 1000.0 for row in selected])
    return interpolate_points(
        X_coords=grid.x, Y_coords=grid.y, values=temperature,
        x_points=xs, y_points=ys,
    )


def case_metrics(
    grid: SandboxGrid,
    rows: list[dict],
    ambient_c: float,
    *,
    predicted: np.ndarray | None = None,
) -> dict[str, Any]:
    """Error metrics for one ambient using rows with ``use = yes``."""
    selected = [
        row for row in rows
        if row["use"] and abs(row["ambient_c"] - ambient_c) < 1e-6
    ]
    if predicted is None:
        raise ValueError("predicted temperatures are required")
    measured = np.array([row["measured_c"] for row in selected])
    published = np.array([row["published_model_c"] for row in selected])
    error = np.asarray(predicted) - measured
    published_error = published - measured
    return {
        "ambient_c": ambient_c,
        "n": int(len(selected)),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "max_abs": float(np.max(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "published_mae": float(np.mean(np.abs(published_error))),
        "published_bias": float(np.mean(published_error)),
        "published_max_abs": float(np.max(np.abs(published_error))),
        "model_minus_published_mae": float(np.mean(np.abs(
            np.asarray(predicted) - published
        ))),
        "errors": [float(v) for v in error],
        "model_c": [float(v) for v in predicted],
        "measured_c": [float(v) for v in measured],
        "published_model_c": [float(v) for v in published],
        "sensors": [row["sensor"] for row in selected],
    }


def hand_energy_balance(
    power_per_heater: float = 20.0, n_heaters: int = 3,
    width: float = 1.53, film: float = 10.0,
) -> dict[str, float]:
    """Top-surface energy balance for the insulated-side case."""
    total_power = power_per_heater * n_heaters
    flux_density = total_power / width
    surface_rise = flux_density / film
    return {
        "total_power_w_per_m": total_power,
        "width_m": width,
        "mean_top_flux_w_per_m2": flux_density,
        "film_w_per_m2_k": film,
        "mean_top_surface_rise_k": surface_rise,
    }


def fit_wall_heat_transfer(
    grid: SandboxGrid,
    rows: list[dict],
    *,
    ambient_c: float = 40.0,
    k_sand: float = 0.3,
    h_low: float = 0.1,
    h_high: float = 1.0e4,
) -> dict[str, float]:
    """Fit a side wall heat-transfer coefficient on one ambient data set."""
    selected = [
        row for row in rows
        if row["use"] and abs(row["ambient_c"] - ambient_c) < 1e-6
    ]
    measured = np.array([row["measured_c"] for row in selected])

    def objective(log_h: float) -> float:
        temperature = solve_sandbox_temperature(
            grid, ambient_c=ambient_c, boundary="sides_robin",
            k_sand=k_sand, wall_h=10.0 ** log_h,
        )
        pred = predict_sandbox_rows(grid, temperature, selected, ambient_c)
        return float(np.mean((pred - measured) ** 2))

    result = optimize.minimize_scalar(
        objective, bounds=(np.log10(h_low), np.log10(h_high)),
        method="bounded", options={"xatol": 0.02},
    )
    h_fit = float(10.0 ** result.x)
    return {
        "wall_h_w_per_m2_k": h_fit,
        "rmse": float(np.sqrt(result.fun)),
        "at_upper_bound": bool(abs(result.x - np.log10(h_high)) < 0.05),
        "h_low": h_low,
        "h_high": h_high,
        "fitted_ambient_c": ambient_c,
        "n_fit_rows": len(selected),
    }


def fit_sand_conductivity(
    grid: SandboxGrid,
    rows: list[dict],
    *,
    ambient_c: float = 40.0,
    k_low: float = 0.05,
    k_high: float = 2.0,
) -> dict[str, float]:
    """Fit sand conductivity on one ambient data set with sides held at ambient."""
    selected = [
        row for row in rows
        if row["use"] and abs(row["ambient_c"] - ambient_c) < 1e-6
    ]
    measured = np.array([row["measured_c"] for row in selected])

    def objective(log_k: float) -> float:
        temperature = solve_sandbox_temperature(
            grid, ambient_c=ambient_c, boundary="sides_ambient",
            k_sand=10.0 ** log_k,
        )
        pred = predict_sandbox_rows(grid, temperature, selected, ambient_c)
        return float(np.mean((pred - measured) ** 2))

    result = optimize.minimize_scalar(
        objective, bounds=(np.log10(k_low), np.log10(k_high)),
        method="bounded", options={"xatol": 0.005},
    )
    k_fit = float(10.0 ** result.x)
    return {
        "sand_k_w_per_m_k": k_fit,
        "rmse": float(np.sqrt(result.fun)),
        "k_low": k_low,
        "k_high": k_high,
        "fitted_ambient_c": ambient_c,
        "n_fit_rows": len(selected),
    }


def measured_ambient_differences(rows: list[dict]) -> dict[str, Any]:
    """Compare temperature rise at the two ambients for matched sensors."""
    by_sensor: dict[str, dict[float, dict]] = {}
    for row in rows:
        if row["use"]:
            by_sensor.setdefault(row["sensor"], {})[row["ambient_c"]] = row
    differences = []
    published_differences = []
    sensors = []
    for sensor in sorted(by_sensor):
        entries = by_sensor[sensor]
        if 40.0 in entries and 3.9 in entries:
            r40 = entries[40.0]
            r39 = entries[3.9]
            measured = (
                (r39["measured_c"] - 3.9) - (r40["measured_c"] - 40.0)
            )
            published = (
                (r39["published_model_c"] - 3.9)
                - (r40["published_model_c"] - 40.0)
            )
            differences.append(float(measured))
            published_differences.append(float(published))
            sensors.append(sensor)
    arr = np.array(differences)
    pub = np.array(published_differences)
    return {
        "sensors": sensors,
        "measured_rise_difference_c": differences,
        "published_rise_difference_c": published_differences,
        "measured_mean_c": float(np.mean(arr)),
        "measured_min_c": float(np.min(arr)),
        "measured_max_c": float(np.max(arr)),
        "published_mean_c": float(np.mean(pub)),
        "published_min_c": float(np.min(pub)),
        "published_max_c": float(np.max(pub)),
        "n": int(len(differences)),
    }
