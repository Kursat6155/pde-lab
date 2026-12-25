"""Time-dependent loading of an illustrative buried single-core cable.

The module reuses the finite-volume operator of :mod:`pdelab.elliptic` in
two dimensions.  All material and geometry values are an illustrative set
for teaching, not a product or an installation.  No plotting or file access
is done here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.special import exp1
from scipy.sparse.linalg import splu, spsolve

from . import cable, elliptic

# ---------------------------------------------------------------------------
# Illustrative cable data (all assumptions in one place)
# ---------------------------------------------------------------------------

ILLUSTRATIVE_CABLE: dict[str, Any] = {
    "description": "illustrative single-core XLPE cable set, not a product",
    "conductor_area_m2": 4.0e-4,
    "conductor_r20_ohm_per_m": 4.31e-5,
    "conductor_alpha_per_k": 0.00393,
    "conductor_conductivity_w_per_m_k": 400.0,
    "conductor_capacity_j_per_m3_k": 3.45e6,
    "conductor_outer_radius_m": float(np.sqrt(4.0e-4 / np.pi)),
    "insulation_outer_radius_m": 0.022,
    "insulation_conductivity_w_per_m_k": 0.286,
    "insulation_capacity_j_per_m3_k": 2.4e6,
    "sheath_outer_radius_m": 0.025,
    "sheath_conductivity_w_per_m_k": 0.20,
    "sheath_capacity_j_per_m3_k": 1.7e6,
    "depth_m": 0.8,
    "soil_resistivity_k_m_per_w": 1.0,
    "soil_conductivity_w_per_m_k": 1.0,
    "soil_capacity_j_per_m3_k": 2.0e6,
    "soil_diffusivity_m2_per_s": 5.0e-7,
    "maximum_conductor_temperature_c": 90.0,
    "reference_ground_temperature_c": 20.0,
    "soil_critical_temperature_c": 50.0,
    "dry_soil_conductivity_factor": 0.4,
    "spacing": "single isolated cable; mutual heating of adjacent cables is neglected",
    "dielectric_losses": "neglected",
    "screen_and_sheath_losses": "neglected",
}

DAILY_LOAD_FACTOR = np.array([
    0.55, 0.55, 0.55, 0.55, 0.55, 0.60,
    0.70, 0.80, 0.90, 0.95, 1.00, 1.00,
    0.95, 0.90, 0.85, 0.90, 1.00, 1.00,
    0.90, 0.80, 0.70, 0.65, 0.60, 0.55,
], dtype=float)


@dataclass
class CableGrid:
    """Stretched 2D Cartesian grid around the buried cable."""

    x_faces: np.ndarray
    y_faces: np.ndarray
    x: np.ndarray
    y: np.ndarray
    volume: np.ndarray
    conductivity: np.ndarray
    capacity: np.ndarray
    fractions: dict[str, np.ndarray]
    source_unit: np.ndarray
    conductor_weights: np.ndarray
    depth: float
    diameter: float
    n_cells: int
    h_fine: float
    box_width: float
    box_depth: float


def _axis_with_window(
    start: float,
    stop: float,
    window: tuple[float, float],
    h_fine: float,
    growth: float,
) -> np.ndarray:
    lo = max(start, min(stop, window[0]))
    hi = max(lo, min(stop, window[1]))
    nf = max(1, int(np.ceil((hi - lo) / h_fine)))
    fine = np.linspace(lo, hi, nf + 1)
    left: list[float] = []
    x = lo
    step = h_fine
    while x - step > start:
        x -= step
        left.append(x)
        step *= growth
    right: list[float] = []
    x = hi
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
        raise ValueError("cable grid construction failed")
    return pts


def build_cable_grid(
    *,
    depth: float | None = None,
    diameter: float | None = None,
    box_width: float = 40.0,
    box_depth: float = 24.0,
    h_fine: float = 0.0015,
    half_window: float = 0.045,
    growth: float = 1.14,
    n_sub: int = 8,
) -> CableGrid:
    """Build the 2D grid and material fields for the illustrative cable."""
    data = ILLUSTRATIVE_CABLE
    depth = float(data["depth_m"] if depth is None else depth)
    r_c = float(data["conductor_outer_radius_m"])
    r_i = float(data["insulation_outer_radius_m"])
    r_s = float(data["sheath_outer_radius_m"])
    diameter = float(2.0 * r_s if diameter is None else diameter)
    if box_width <= 2.0 * r_s or box_depth <= depth + r_s:
        raise ValueError("box must contain the cable")
    xf = _axis_with_window(
        -0.5 * box_width, 0.5 * box_width, (-half_window, half_window),
        h_fine, growth,
    )
    yf = _axis_with_window(
        -box_depth, 0.0, (-depth - half_window, -depth + half_window),
        h_fine, growth,
    )
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    dx = np.diff(xf)
    dy = np.diff(yf)
    volume = dx[:, None] * dy[None, :]
    f_c = cable.circle_area_fractions(
        xf, yf, 0.0, -depth, r_c, n_sub=n_sub
    )
    f_i_out = cable.circle_area_fractions(
        xf, yf, 0.0, -depth, r_i, n_sub=n_sub
    )
    f_s_out = cable.circle_area_fractions(
        xf, yf, 0.0, -depth, r_s, n_sub=n_sub
    )
    f_ins = np.clip(f_i_out - f_c, 0.0, None)
    f_sheathe = np.clip(f_s_out - f_i_out, 0.0, None)
    f_soil = np.clip(1.0 - f_s_out, 0.0, 1.0)
    fractions = {
        "conductor": f_c,
        "insulation": f_ins,
        "sheath": f_sheathe,
        "soil": f_soil,
    }
    # A cut cell holds layers in series in the radial direction; the
    # area-weighted harmonic mean keeps thin low-conductivity layers from
    # being short-circuited by a large-conductivity fraction.
    conductivity = 1.0 / (
        f_c / data["conductor_conductivity_w_per_m_k"]
        + f_ins / data["insulation_conductivity_w_per_m_k"]
        + f_sheathe / data["sheath_conductivity_w_per_m_k"]
        + f_soil / data["soil_conductivity_w_per_m_k"]
    )
    capacity = (
        f_c * data["conductor_capacity_j_per_m3_k"]
        + f_ins * data["insulation_capacity_j_per_m3_k"]
        + f_sheathe * data["sheath_capacity_j_per_m3_k"]
        + f_soil * data["soil_capacity_j_per_m3_k"]
    )
    conductor_area = float(np.sum(f_c * volume))
    source_unit = f_c / conductor_area
    weights = f_c * volume / conductor_area
    return CableGrid(
        x_faces=xf, y_faces=yf, x=xc, y=yc, volume=volume,
        conductivity=conductivity, capacity=capacity,
        fractions=fractions, source_unit=source_unit,
        conductor_weights=weights, depth=depth, diameter=diameter,
        n_cells=int(volume.size), h_fine=h_fine, box_width=box_width,
        box_depth=box_depth,
    )


def _cable_system(grid: CableGrid) -> elliptic.System:
    bc = {
        "top": ("dirichlet", 0.0),
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
    }
    return elliptic.build_cartesian_system(
        grid.x_faces, grid.y_faces, grid.conductivity, 0.0, bc
    )


def _conductor_temperature(grid: CableGrid, field: np.ndarray) -> float:
    return float(np.sum(grid.conductor_weights * field))


def solve_steady_cable(
    grid: CableGrid, *, power_per_length: float = 1.0
) -> dict[str, Any]:
    """Steady 2D cable field for a constant linear power."""
    system = _cable_system(grid)
    source = grid.source_unit * float(power_per_length)
    bc = {
        "top": ("dirichlet", 0.0),
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
    }
    T = np.asarray(
        spsolve(system.matrix, system.rhs(bc) + source.ravel() * grid.volume.ravel())
    ).reshape(len(grid.x), len(grid.y))
    return {
        "temperature": T,
        "conductor_temperature_k": _conductor_temperature(grid, T),
        "thermal_resistance_k_m_per_w": (
            _conductor_temperature(grid, T) / float(power_per_length)
            if power_per_length != 0.0 else float("nan")
        ),
    }


def analytic_internal_resistance() -> dict[str, float]:
    """Cylindrical layer resistances of the illustrative cable."""
    data = ILLUSTRATIVE_CABLE
    r_c = float(data["conductor_outer_radius_m"])
    r_i = float(data["insulation_outer_radius_m"])
    r_s = float(data["sheath_outer_radius_m"])
    k_i = float(data["insulation_conductivity_w_per_m_k"])
    k_s = float(data["sheath_conductivity_w_per_m_k"])
    r_ins = float(np.log(r_i / r_c) / (2.0 * np.pi * k_i))
    r_sheath = float(np.log(r_s / r_i) / (2.0 * np.pi * k_s))
    return {
        "insulation_k_m_per_w": r_ins,
        "sheath_k_m_per_w": r_sheath,
        "total_internal_k_m_per_w": r_ins + r_sheath,
    }


def analytic_total_resistance() -> dict[str, float]:
    data = ILLUSTRATIVE_CABLE
    internal = analytic_internal_resistance()
    external = cable.bipolar_thermal_resistance(
        float(data["soil_resistivity_k_m_per_w"]),
        float(data["depth_m"]),
        float(2.0 * data["sheath_outer_radius_m"]),
    )
    return {
        **internal,
        "external_bipolar_k_m_per_w": float(external),
        "total_k_m_per_w": float(internal["total_internal_k_m_per_w"] + external),
    }


def _cable_mass(grid: CableGrid) -> np.ndarray:
    return (grid.capacity * grid.volume).ravel()


def _assemble_cable_problem(grid: CableGrid):
    system = _cable_system(grid)
    mass = _cable_mass(grid)
    source_vec = (grid.source_unit * grid.volume).ravel()
    return system.matrix.tocsc(), mass, source_vec


def solve_transient_cable(
    grid: CableGrid,
    power_history: np.ndarray | float,
    *,
    dt_hours: float = 1.0,
    theta: float = 0.5,
    initial_temperature_k: float = 0.0,
    observe: str = "conductor",
) -> dict[str, Any]:
    """Step the 2D cable field with a piecewise-constant linear power history.

    ``power_history`` is a scalar (constant) or an array with one value per
    time step in W/m.  The time levels run from 0 to ``n_steps * dt`` and the
    returned series has length ``n_steps + 1``.  The linear problem with fixed
    properties is used here; temperature-dependent resistance is treated in
    :mod:`pdelab.runaway`.
    """
    matrix, mass, source_vec = _assemble_cable_problem(grid)
    n_cells = matrix.shape[0]
    if np.ndim(power_history) == 0:
        n_steps = 1
        powers = np.full(1, float(power_history))
    else:
        powers = np.asarray(power_history, dtype=float).ravel()
        n_steps = len(powers)
    if n_steps < 1 or dt_hours <= 0 or not (0.0 <= theta <= 1.0):
        raise ValueError("invalid transient parameters")
    dt = dt_hours * 3600.0
    M = sparse.diags(mass)
    lhs = (M + dt * theta * matrix).tocsc()
    lu = splu(lhs)
    rhs_matrix = M - dt * (1.0 - theta) * matrix
    u = np.full(n_cells, float(initial_temperature_k), dtype=float)
    series = np.empty(n_steps + 1, dtype=float)
    series[0] = _conductor_temperature(grid, u.reshape(len(grid.x), len(grid.y)))
    for step in range(n_steps):
        rhs = rhs_matrix @ u + dt * powers[step] * source_vec
        u = lu.solve(rhs)
        series[step + 1] = _conductor_temperature(
            grid, u.reshape(len(grid.x), len(grid.y))
        )
    times_hours = np.arange(n_steps + 1, dtype=float) * dt_hours
    return {
        "times_hours": times_hours,
        "conductor_temperature_k": series,
        "final_field": u.reshape(len(grid.x), len(grid.y)),
        "n_steps": int(n_steps),
    }


def step_response(
    grid: CableGrid,
    *,
    dt_hours: float = 1.0,
    n_steps: int = 240,
    theta: float = 0.5,
    refine_early: bool = True,
    schedule_scale: float = 1.0,
) -> dict[str, Any]:
    """Conductor step response per unit linear power in K m/W.

    With ``refine_early`` and hourly output, implicit Euler is run with small
    substeps early (1/128 h to 4 h, 1/32 h to 12 h, 1/8 h to 24 h) and
    hourly steps after 24 h.  The returned ``internal_*`` arrays contain every
    internal time level, which is useful for convolution.  Setting
    ``refine_early=False`` recovers uniform stepping.
    """
    if n_steps < 1 or dt_hours <= 0 or schedule_scale <= 0:
        raise ValueError("invalid step response parameters")
    if not refine_early or abs(dt_hours - 1.0) > 1e-12:
        result = solve_transient_cable(
            grid, np.ones(n_steps), dt_hours=dt_hours, theta=theta,
        )
        values = np.asarray(result["conductor_temperature_k"], dtype=float)
        times = np.asarray(result["times_hours"], dtype=float)
        return {
            "times_hours": times,
            "response_k_m_per_w": values,
            "dt_hours": float(dt_hours),
            "n_steps": int(n_steps),
            "internal_times_hours": times.copy(),
            "internal_response_k_m_per_w": values.copy(),
            "refined": False,
        }
    matrix, mass, source_vec = _assemble_cable_problem(grid)
    M = sparse.diags(mass)
    n_cells = matrix.shape[0]
    u = np.zeros(n_cells, dtype=float)
    total_hours = float(n_steps)
    phases = [
        (0.0, 4.0, 1.0 / 128.0),
        (4.0, 12.0, 1.0 / 32.0),
        (12.0, 24.0, 1.0 / 8.0),
        (24.0, float("inf"), 1.0),
    ]
    shape = (len(grid.x), len(grid.y))
    internal_times = [0.0]
    internal_values = [0.0]
    time_hours = 0.0
    for start, stop, base_dt in phases:
        if start >= total_hours:
            break
        end = min(stop, total_hours)
        if end <= start:
            continue
        dt_local = base_dt / float(schedule_scale)
        count = max(1, int(round((end - start) / dt_local)))
        dt_local = (end - start) / count
        dt_seconds = dt_local * 3600.0
        lhs = (M + dt_seconds * theta * matrix).tocsc()
        lu = splu(lhs)
        rhs_matrix = M - dt_seconds * (1.0 - theta) * matrix
        source_step = dt_seconds * source_vec
        for _ in range(count):
            rhs = rhs_matrix @ u + source_step
            u = lu.solve(rhs)
            time_hours += dt_local
            value = _conductor_temperature(grid, u.reshape(shape))
            internal_times.append(time_hours)
            internal_values.append(value)
    internal_times_arr = np.asarray(internal_times, dtype=float)
    internal_values_arr = np.asarray(internal_values, dtype=float)
    hourly_times = np.arange(n_steps + 1, dtype=float)
    hourly_values = np.interp(hourly_times, internal_times_arr,
                              internal_values_arr)
    return {
        "times_hours": hourly_times,
        "response_k_m_per_w": hourly_values,
        "dt_hours": 1.0,
        "n_steps": int(n_steps),
        "internal_times_hours": internal_times_arr,
        "internal_response_k_m_per_w": internal_values_arr,
        "refined": True,
        "schedule_scale": float(schedule_scale),
    }


def convolve_step_response(
    step_values: np.ndarray,
    load_values: np.ndarray,
) -> np.ndarray:
    """Discrete convolution of a unit step response with piecewise load.

    Both arrays start at time zero and use the same time step.  ``step_values``
    is the response after k steps to a unit input on every step (with
    ``step_values[0] = 0``).  ``load_values`` is the input on steps
    ``0, 1, ..., n_steps - 1``.  The returned series has length ``n_steps + 1``.
    """
    s = np.asarray(step_values, dtype=float)
    u = np.asarray(load_values, dtype=float)
    if s.ndim != 1 or u.ndim != 1 or len(s) < len(u) + 1:
        raise ValueError("step response must cover the load history")
    increments = np.diff(np.concatenate([[0.0], u]))
    out = np.zeros(len(u) + 1, dtype=float)
    for k, inc in enumerate(increments):
        if inc != 0.0:
            out[k + 1:] += inc * s[1:len(u) - k + 1]
    return out


def periodic_daily_response(
    step_times_hours: np.ndarray,
    step_values_k_m_per_w: np.ndarray,
    load_factor: np.ndarray,
    *,
    steady_resistance_k_m_per_w: float,
    sub_steps_per_hour: int = 64,
    n_past_hours: int = 720,
) -> dict[str, Any]:
    """Periodic response to a piecewise-constant hourly load by convolution.

    The hourly current factor ``load_factor`` is repeated with a 24 h period
    and held constant within each hour.  The voltage/temperature response is
    obtained from the unit step response by linear superposition, including
    the jumps at hour boundaries.  Times inside each hour are evaluated on a
    grid of ``sub_steps_per_hour`` points.
    """
    times = np.asarray(step_times_hours, dtype=float)
    values = np.asarray(step_values_k_m_per_w, dtype=float)
    factor = np.asarray(load_factor, dtype=float)
    if times.ndim != 1 or values.shape != times.shape or len(times) < 2:
        raise ValueError("step response must be one-dimensional and matched")
    if factor.shape != (24,):
        raise ValueError("load_factor must have 24 hourly values")
    if sub_steps_per_hour < 1 or n_past_hours < 24:
        raise ValueError("invalid convolution parameters")
    if n_past_hours % 24 != 0:
        raise ValueError("n_past_hours must be a whole number of days")
    if times[-1] < n_past_hours - 1e-9:
        raise ValueError("step response does not cover n_past_hours")
    power = factor ** 2
    mean_power = float(np.mean(power))
    zero_mean = power - mean_power
    s_grid = np.arange(sub_steps_per_hour, dtype=float) / float(
        sub_steps_per_hour
    )
    # Convolution with the step response as pulse response:
    # live intervals k use S(k + s) - S(k - 1 + s), with S(t < 0) = 0.
    lag_response = np.empty((n_past_hours, sub_steps_per_hour), dtype=float)
    for k in range(n_past_hours):
        lag_response[k] = np.interp(k + s_grid, times, values)
    delta_response = np.empty_like(lag_response)
    delta_response[0] = lag_response[0]
    delta_response[1:] = lag_response[1:] - lag_response[:-1]
    hour_index = np.arange(24)[:, None]
    k_index = np.arange(n_past_hours)[None, :]
    pulse_coefficients = zero_mean[(hour_index - k_index) % 24]
    zero_part = pulse_coefficients @ delta_response
    total = mean_power * float(steady_resistance_k_m_per_w) + zero_part
    times_hours = (
        np.arange(24)[:, None] + s_grid[None, :]
    ).ravel()
    total_flat = total.ravel()
    peak_index = int(np.argmax(total_flat))
    boundary = total[:, 0]
    peak_boundary_index = int(np.argmax(boundary))
    inside = total[:, 1:] if sub_steps_per_hour > 1 else np.empty((24, 0))
    if inside.size:
        peak_inside = float(np.max(inside))
        inside_flat_index = int(np.argmax(inside))
        inside_hour = inside_flat_index // (sub_steps_per_hour - 1)
        inside_s = (inside_flat_index % (sub_steps_per_hour - 1) + 1) / (
            sub_steps_per_hour
        )
        inside_time = float(inside_hour + inside_s)
    else:
        peak_inside = float(boundary[0])
        inside_time = 0.0
    return {
        "phase_times_hours": times_hours,
        "total_rise_k_m_per_w": total_flat,
        "hourly_boundary_rise_k_m_per_w": boundary,
        "mean_power_factor": mean_power,
        "mean_load_factor": float(np.mean(factor)),
        "peak_rise_k_m_per_w": float(total_flat[peak_index]),
        "peak_phase_hour": float(times_hours[peak_index]),
        "peak_hour_index": int(times_hours[peak_index]),
        "peak_fraction_into_hour": float(times_hours[peak_index] % 1.0),
        "peak_end_of_hour_rise_k_m_per_w": float(boundary[peak_boundary_index]),
        "peak_end_of_hour_time_hours": float(peak_boundary_index),
        "peak_inside_hours_rise_k_m_per_w": peak_inside,
        "peak_inside_time_hours": inside_time,
        "sub_steps_per_hour": int(sub_steps_per_hour),
        "n_past_hours": int(n_past_hours),
    }


# ---------------------------------------------------------------------------
# Exact line source with image and its 2D verification
# ---------------------------------------------------------------------------


def line_source_with_image_temperature(
    r: np.ndarray | float,
    r_image: np.ndarray | float,
    t: np.ndarray | float,
    *,
    power_per_length: float = 1.0,
    conductivity: float = 1.0,
    diffusivity: float = 5.0e-7,
) -> np.ndarray:
    """Temperature rise of a line source and negative image switched on at t=0."""
    r = np.asarray(r, dtype=float)
    ri = np.asarray(r_image, dtype=float)
    t = np.asarray(t, dtype=float)
    if np.any(t <= 0):
        raise ValueError("time must be positive")
    factor = 1.0 / (4.0 * diffusivity * t)
    return (
        power_per_length / (4.0 * np.pi * conductivity)
        * (exp1(r ** 2 * factor) - exp1(ri ** 2 * factor))
    )


def build_line_source_grid(
    *,
    depth: float = 0.8,
    box_width: float = 60.0,
    box_depth: float = 40.0,
    h_fine: float = 0.0025,
    half_window: float = 0.035,
    growth: float = 1.16,
    source_radius: float = 0.005,
    n_sub: int = 8,
) -> dict[str, Any]:
    xf = _axis_with_window(
        -0.5 * box_width, 0.5 * box_width, (-half_window, half_window),
        h_fine, growth,
    )
    yf = _axis_with_window(
        -box_depth, 0.0, (-depth - half_window, -depth + half_window),
        h_fine, growth,
    )
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    volume = (np.diff(xf)[:, None]) * (np.diff(yf)[None, :])
    frac = cable.circle_area_fractions(
        xf, yf, 0.0, -depth, source_radius, n_sub=n_sub
    )
    source = frac / float(np.sum(frac * volume))
    data = ILLUSTRATIVE_CABLE
    k = float(data["soil_conductivity_w_per_m_k"])
    cap = float(data["soil_capacity_j_per_m3_k"])
    return {
        "x_faces": xf, "y_faces": yf, "x": xc, "y": yc,
        "volume": volume, "source_unit": source, "conductivity": k,
        "capacity": cap, "depth": depth, "source_radius": source_radius,
    }


def solve_line_source_step(
    grid: dict[str, Any],
    times_hours: np.ndarray,
    *,
    probe_points: tuple[tuple[float, float], ...],
    theta: float = 0.5,
) -> dict[str, Any]:
    """2D transient of a line source with image at given times from 0."""
    times_hours = np.asarray(times_hours, dtype=float)
    if np.any(np.diff(times_hours) <= 0) or times_hours[0] <= 0:
        raise ValueError("times must be positive and increasing")
    bc = {
        "top": ("dirichlet", 0.0),
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
    }
    system = elliptic.build_cartesian_system(
        grid["x_faces"], grid["y_faces"], grid["conductivity"], 0.0, bc
    )
    matrix = system.matrix.tocsc()
    mass = (grid["capacity"] * grid["volume"]).ravel()
    source = (grid["source_unit"] * grid["volume"]).ravel()
    M = sparse.diags(mass)
    n_cells = matrix.shape[0]
    u = np.zeros(n_cells, dtype=float)
    probe_series = np.empty((len(times_hours), len(probe_points)), dtype=float)
    previous_time = 0.0
    for index, t_h in enumerate(times_hours):
        t_s = float(t_h) * 3600.0
        dt = t_s - previous_time
        lhs = (M + dt * theta * matrix).tocsc()
        lu = splu(lhs)
        rhs = (M - dt * (1.0 - theta) * matrix) @ u + dt * source
        u = lu.solve(rhs)
        previous_time = t_s
        field = u.reshape(len(grid["x"]), len(grid["y"]))
        for j, (px, py) in enumerate(probe_points):
            probe_series[index, j] = cable.interpolate_points(
                X_coords=grid["x"], Y_coords=grid["y"], values=field,
                x_points=px, y_points=py,
            )
    return {
        "times_hours": times_hours,
        "probe_temperature_k_m_per_w": probe_series,
        "final_field": u.reshape(len(grid["x"]), len(grid["y"])),
        "n_cells": int(n_cells),
    }
