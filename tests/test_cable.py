import math

import numpy as np
import pytest

from pdelab import cable, data


def test_sandbox_data_loading_and_flags():
    rows = data.load_sandbox_measurements()
    assert len(rows) == 34
    assert sum(row["use"] for row in rows) == 30
    assert sum(not row["use"] for row in rows) == 4
    rows_40 = data.ambient_rows(rows, 40.0)
    rows_39 = data.ambient_rows(rows, 3.9)
    assert len(rows_40) == 13
    assert len(rows_39) == 17
    assert all(row["sensor"] != "T25" for row in rows)
    flagged = [row for row in rows if row["sensor"] == "T09" and row["ambient_c"] == 3.9]
    assert flagged and flagged[0]["use"] and "repeats" in flagged[0]["note"]
    unused = [row for row in rows if not row["use"]]
    assert {row["sensor"] for row in unused} == {"T10", "T13", "T24", "T14"}
    assert all(row["ambient_c"] == 40.0 for row in unused)


def test_bipolar_and_line_source_resistance():
    exact = cable.bipolar_thermal_resistance(1.0, 0.8, 0.1)
    approx = cable.line_source_thermal_resistance(1.0, 0.8, 0.1)
    u = 16.0
    assert exact == pytest.approx(math.acosh(u) / (2.0 * math.pi))
    assert approx == pytest.approx(math.log(2.0 * u) / (2.0 * math.pi))
    assert exact == pytest.approx(0.5514333475, abs=1e-9)
    assert approx == pytest.approx(0.5515890004, abs=1e-9)
    assert exact < approx
    # scaling with resistivity and depth
    assert cable.bipolar_thermal_resistance(2.0, 0.8, 0.1) == pytest.approx(2 * exact)
    with pytest.raises(ValueError):
        cable.bipolar_thermal_resistance(0.0, 0.8, 0.1)


def test_buried_cable_numerical_solution_and_field():
    result = cable.solve_buried_cable(
        resistivity=1.0, depth=0.8, diameter=0.1,
        box_width=8.0 * 0.8, box_depth=5.0 * 0.8,
        h_fine=0.01, growth=1.08, n_angles=64,
    )
    assert result["resistance"] > 0
    assert abs(result["resistance"] - result["approximation"]) < 0.02
    assert result["temperature"].shape == (
        len(result["x_faces"]) - 1, len(result["y_faces"]) - 1
    )
    assert result["exact"] == pytest.approx(0.5514333475, abs=1e-8)
    point = cable.interpolate_points(
        X_coords=np.array([0.0, 1.0]), Y_coords=np.array([0.0, 1.0]),
        values=np.array([[1.0, 2.0], [3.0, 4.0]]),
        x_points=0.5, y_points=0.5,
    )
    assert point == pytest.approx(2.5)


def test_hand_energy_balance():
    balance = cable.hand_energy_balance()
    assert balance["total_power_w_per_m"] == pytest.approx(60.0)
    assert balance["mean_top_flux_w_per_m2"] == pytest.approx(60.0 / 1.53)
    assert balance["mean_top_surface_rise_k"] == pytest.approx(60.0 / 1.53 / 10.0)
    assert balance["mean_top_flux_w_per_m2"] == pytest.approx(39.215686, rel=1e-6)


def test_sandbox_cases_and_linearity():
    rows = data.load_sandbox_measurements()
    grid = cable.build_sandbox_grid(h_fine=0.012)
    t_ins_40 = cable.solve_sandbox_temperature(
        grid, ambient_c=40.0, boundary="insulated"
    )
    t_ins_39 = cable.solve_sandbox_temperature(
        grid, ambient_c=3.9, boundary="insulated"
    )
    assert np.max(np.abs((t_ins_40 - t_ins_39) - 36.1)) < 1e-6
    pred_ins = cable.predict_sandbox_rows(grid, t_ins_40, rows, 40.0)
    metrics_ins = cable.case_metrics(grid, rows, 40.0, predicted=pred_ins)
    assert metrics_ins["mae"] > 30.0
    assert metrics_ins["bias"] > 30.0

    t_held_40 = cable.solve_sandbox_temperature(
        grid, ambient_c=40.0, boundary="sides_ambient"
    )
    t_held_39 = cable.solve_sandbox_temperature(
        grid, ambient_c=3.9, boundary="sides_ambient"
    )
    pred_held_40 = cable.predict_sandbox_rows(grid, t_held_40, rows, 40.0)
    pred_held_39 = cable.predict_sandbox_rows(grid, t_held_39, rows, 3.9)
    metrics_held_40 = cable.case_metrics(
        grid, rows, 40.0, predicted=pred_held_40
    )
    metrics_held_39 = cable.case_metrics(
        grid, rows, 3.9, predicted=pred_held_39
    )
    assert metrics_held_40["mae"] < 5.0
    assert metrics_held_39["mae"] < 5.0
    # A linear model shifts by exactly the ambient change everywhere.
    assert np.max(
        np.abs((t_held_40 - t_held_39) - 36.1)
    ) < 1e-6

    with pytest.raises(ValueError):
        cable.solve_sandbox_temperature(grid, ambient_c=40.0, boundary="sides_robin")


def test_fits_on_40_predict_39_and_ambient_difference():
    rows = data.load_sandbox_measurements()
    grid = cable.build_sandbox_grid(h_fine=0.015)
    wall = cable.fit_wall_heat_transfer(
        grid, rows, ambient_c=40.0, h_high=100.0
    )
    assert wall["wall_h_w_per_m2_k"] > 10.0
    for ambient in (40.0, 3.9):
        temperature = cable.solve_sandbox_temperature(
            grid, ambient_c=ambient, boundary="sides_robin",
            wall_h=wall["wall_h_w_per_m2_k"],
        )
        pred = cable.predict_sandbox_rows(grid, temperature, rows, ambient)
        metrics = cable.case_metrics(grid, rows, ambient, predicted=pred)
        assert metrics["mae"] < 8.0

    fit = cable.fit_sand_conductivity(grid, rows, ambient_c=40.0)
    assert 0.2 < fit["sand_k_w_per_m_k"] < 0.5
    base_40 = cable.solve_sandbox_temperature(
        grid, ambient_c=40.0, boundary="sides_ambient"
    )
    fit_40 = cable.solve_sandbox_temperature(
        grid, ambient_c=40.0, boundary="sides_ambient",
        k_sand=fit["sand_k_w_per_m_k"],
    )
    base_pred = cable.predict_sandbox_rows(grid, base_40, rows, 40.0)
    fit_pred = cable.predict_sandbox_rows(grid, fit_40, rows, 40.0)
    assert cable.case_metrics(
        grid, rows, 40.0, predicted=fit_pred
    )["mae"] <= cable.case_metrics(
        grid, rows, 40.0, predicted=base_pred
    )["mae"] + 1e-6

    differences = cable.measured_ambient_differences(rows)
    assert differences["n"] == 13
    assert differences["measured_mean_c"] == pytest.approx(3.7008, abs=1e-3)
    assert differences["measured_min_c"] == pytest.approx(-0.42, abs=1e-6)
    assert differences["measured_max_c"] == pytest.approx(6.37, abs=1e-6)
    assert differences["published_mean_c"] == pytest.approx(3.3769, abs=1e-3)


def test_subcell_area_fractions_and_source_total():
    grid = cable.build_sandbox_grid(h_fine=0.012, h_coarse=0.03)
    total_fraction = (
        grid.sand_fraction + grid.glass_fraction + grid.aluminium_fraction
    )
    assert np.max(np.abs(total_fraction - 1.0)) < 1e-12
    total_power = float(np.sum(grid.source * grid.volume))
    assert total_power == pytest.approx(60.0, rel=1e-10)
    assert np.all(grid.source[grid.aluminium_fraction == 0.0] == 0.0)
    circle = cable.circle_area_fractions(
        np.linspace(0.0, 0.2, 101), np.linspace(0.0, 0.2, 101),
        0.10, 0.10, 0.05, n_sub=8,
    )
    dx = 0.002
    area = float(np.sum(circle) * dx * dx)
    assert area == pytest.approx(np.pi * 0.05 ** 2, rel=0.01)


def test_isothermal_disc_tends_to_bipolar_and_uniform_to_line_source():
    exact = cable.bipolar_thermal_resistance(1.0, 0.15, 0.1)
    approx = cable.line_source_thermal_resistance(1.0, 0.15, 0.1)
    assert approx > exact
    coarse = cable.solve_buried_cable(
        resistivity=1.0, depth=0.15, diameter=0.1, box_width=9.6,
        box_depth=4.8, h_fine=0.005, cable_conductivity=1.0e6,
    )
    fine = cable.solve_buried_cable(
        resistivity=1.0, depth=0.15, diameter=0.1, box_width=9.6,
        box_depth=4.8, h_fine=0.0025, cable_conductivity=1.0e6,
    )
    uniform = cable.solve_buried_cable(
        resistivity=1.0, depth=0.15, diameter=0.1, box_width=9.6,
        box_depth=4.8, h_fine=0.005,
    )
    assert abs(fine["resistance"] - exact) < abs(coarse["resistance"] - exact)
    assert abs(uniform["resistance"] - approx) < abs(uniform["resistance"] - exact)


def test_results_contain_implied_fill_depth_and_grid_uncertainty():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    results = json.loads(
        (root / "results" / "cable_results.json").read_text(encoding="utf-8")
    )
    assert results["inputs"]["sandbox"]["implied_fill_depth_m"] == pytest.approx(
        1.38 / (1.56 * 1.06)
    )
    assert "bottom_1_06_m_below_surface" not in results["sensitivities"]
    assert "fill_depth_0_83_m" in results["sensitivities"]
    assert results["grid_uncertainty"]["by_boundary"]["sides_ambient"][
        "max_abs_k"
    ] < 0.3
    shallow = results["isothermal_check"]["shallow_u3"]
    assert shallow["approximation"] > shallow["exact"]
