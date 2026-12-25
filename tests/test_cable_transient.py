import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdelab import cable, cable_transient as ct

ROOT = Path(__file__).resolve().parents[1]


def test_line_source_with_image_limit_and_steady():
    k = 1.0
    alpha = 5.0e-7
    r = 0.05
    r_image = 1.6
    value = ct.line_source_with_image_temperature(
        r, r_image, 1.0e10, conductivity=k, diffusivity=alpha
    )
    steady = cable.line_source_thermal_resistance(1.0, 0.8, 0.1)
    assert float(value) == pytest.approx(steady, abs=1e-4)
    # Image term lowers the temperature relative to the infinite medium.
    infinite = ct.line_source_with_image_temperature(
        r, 1.0e12, 1.0e7, conductivity=k, diffusivity=alpha
    )
    with_image = ct.line_source_with_image_temperature(
        r, r_image, 1.0e7, conductivity=k, diffusivity=alpha
    )
    assert infinite > with_image > 0.0


def test_cable_grid_steady_resistance_and_superposition():
    grid = ct.build_cable_grid()
    fractions_sum = sum(grid.fractions.values())
    assert np.max(np.abs(fractions_sum - 1.0)) < 1e-12
    steady = ct.solve_steady_cable(grid)
    analytic = ct.analytic_total_resistance()["total_k_m_per_w"]
    assert steady["thermal_resistance_k_m_per_w"] == pytest.approx(
        analytic, rel=0.002
    )
    assert grid.source_unit.sum() * 0.0 == 0.0
    assert float(np.sum(grid.source_unit * grid.volume)) == pytest.approx(1.0)

    n_steps = 24
    step = ct.step_response(
        grid, dt_hours=1.0, n_steps=n_steps, theta=1.0, refine_early=False,
    )
    s = step["response_k_m_per_w"]
    assert s[0] == 0.0
    assert np.all(np.diff(s) > 0.0)
    assert s[-1] < steady["thermal_resistance_k_m_per_w"]

    load = np.linspace(0.2, 1.4, n_steps)
    direct = ct.solve_transient_cable(
        grid, load, dt_hours=1.0, theta=1.0
    )["conductor_temperature_k"]
    convolution = ct.convolve_step_response(s, load)
    assert np.max(np.abs(convolution - direct)) < 1e-10


def test_transient_results_and_illustrative_data():
    data = ct.ILLUSTRATIVE_CABLE
    for key in (
        "conductor_area_m2", "conductor_r20_ohm_per_m",
        "conductor_alpha_per_k", "insulation_outer_radius_m",
        "sheath_outer_radius_m", "depth_m", "spacing",
        "soil_resistivity_k_m_per_w", "soil_critical_temperature_c",
        "dielectric_losses", "screen_and_sheath_losses",
    ):
        assert key in data
    results = json.loads(
        (ROOT / "results" / "cable_transient_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert results["line_source_verification"]["max_relative_error"] < 0.02
    assert len(results["line_source_verification"]["checkpoints"]) == 6
    assert abs(results["steady_comparison"]["total_relative_error_pct"]) < 0.5
    daily = results["daily_cycle"]
    assert 1.05 < daily["cyclic_rating_factor"] < 1.12
    assert daily["steady_temperature_at_same_peak_current_c"] > 90.0
    assert daily["superposition_check"]["max_abs_difference_k_m_per_w"] < 1e-10
    assert daily["peak_end_of_hour_rise_k_m_per_w"] == pytest.approx(
        daily["periodic_peak_rise_k_m_per_w"]
    )
    assert 0.0 < daily["peak_inside_hours_rise_k_m_per_w"] < daily[
        "peak_end_of_hour_rise_k_m_per_w"
    ]
    assert daily["peak_time_step_error_k_m_per_w"] < 0.001
    times = [c["time_to_limit_hours"] for c in
             results["emergency_overload"]["cases"]]
    assert 1.0 < times[0] < 1.5
    assert 0.2 < times[1] < 0.5
    for case in results["emergency_overload"]["cases"]:
        assert 0.0 < case["time_step_error_hours"] < 0.01
    assert results["daily_cycle"]["mean_squared_load_factor"] == pytest.approx(
        float(np.mean(ct.DAILY_LOAD_FACTOR ** 2))
    )
    assert math.isclose(results["step_response"]["selected"][0]["response_k_m_per_w"],
                        results["step_response"]["response_k_m_per_w"][1], rel_tol=1e-12)
    line = results["line_source_verification"]
    cause = line["cause_study"]
    assert cause["original_excess_over_exact_k_m_per_w"] > 0.001
    assert abs(cause["variations"]["smaller_source_disc"][
        "change_from_original_k_m_per_w"
    ]) < 1e-5
    assert cause["variations"]["slower_stretching"][
        "change_from_original_k_m_per_w"
    ] < -0.001
    assert cause["variations"]["larger_box"][
        "change_from_original_k_m_per_w"
    ] > 0.0
    assert abs(cause["bilinear_interpolation_bias_k_m_per_w"]) < 0.0005
    assert line["time_step_study"]["max_abs_difference_k_m_per_w"] < 0.005
    study = results["step_response"]["time_step_study"]
    assert study["uniform_1h"]["max_relative_error_first_24h"] > 0.1
    assert study["adaptive_coarse"]["max_relative_error_first_24h"] < 0.005
    assert results["step_response"]["response_k_m_per_w"][1] == pytest.approx(
        0.5347, abs=0.002
    )


def test_independent_radial_check_matches_2d_first_day():
    """Independent 1D radial layered cable vs 2D transient (image negligible)."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from pdelab import elliptic

    data = ct.ILLUSTRATIVE_CABLE
    r_c = float(data["conductor_outer_radius_m"])
    r_i = float(data["insulation_outer_radius_m"])
    r_s = float(data["sheath_outer_radius_m"])
    h0, growth, r_out = 0.000125, 1.03, 3.0
    bounds = [0.0, r_c, r_i, r_s]
    points = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = max(1, int(round((b - a) / h0)))
        points.extend(np.linspace(a, b, n + 1)[:-1])
    x, step = r_s, h0
    while x < r_out:
        step *= growth
        x = min(r_out, x + step)
        points.append(x)
    faces = np.array(sorted(set(np.round(points, 12))))
    r = 0.5 * (faces[:-1] + faces[1:])
    volume = np.pi * (faces[1:] ** 2 - faces[:-1] ** 2)
    k = np.where(
        r < r_c, data["conductor_conductivity_w_per_m_k"],
        np.where(
            r < r_i, data["insulation_conductivity_w_per_m_k"],
            np.where(
                r < r_s, data["sheath_conductivity_w_per_m_k"],
                data["soil_conductivity_w_per_m_k"],
            ),
        ),
    )
    capacity = np.where(
        r < r_c, data["conductor_capacity_j_per_m3_k"],
        np.where(
            r < r_i, data["insulation_capacity_j_per_m3_k"],
            np.where(
                r < r_s, data["sheath_capacity_j_per_m3_k"],
                data["soil_capacity_j_per_m3_k"],
            ),
        ),
    )
    source = np.where(r < r_c, 1.0 / (np.pi * r_c ** 2), 0.0)
    bc = {"outer": ("dirichlet", 0.0)}
    system = elliptic.build_radial_system(faces, k, source, bc)
    mass = sparse.diags(capacity * volume)
    dt_hours = 1.0 / 64.0
    dt = dt_hours * 3600.0
    lu = splu((mass + dt * system.matrix).tocsc())
    u = np.zeros(len(r))
    weights = volume * (r < r_c)
    weights /= weights.sum()
    radial = {}
    for step_index in range(1, int(round(24.0 / dt_hours)) + 1):
        u = lu.solve(mass @ u + dt * system.rhs(bc))
        t_h = step_index * dt_hours
        if abs(t_h - round(t_h)) < 1e-9 and int(round(t_h)) in (
            1, 2, 4, 8, 12, 24
        ):
            radial[int(round(t_h))] = float(np.sum(weights * u))

    grid = ct.build_cable_grid()
    two_d = ct.step_response(grid, n_steps=24, theta=1.0)
    for hour, value in radial.items():
        assert value == pytest.approx(0.54, abs=0.02) if hour == 1 else True
        model = float(two_d["response_k_m_per_w"][hour])
        assert abs(model - value) / value < 0.005, (hour, model, value)
