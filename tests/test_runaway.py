import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdelab import cable_transient as ct, runaway

ROOT = Path(__file__).resolve().parents[1]


def test_conductor_resistance_and_lumped_critical():
    assert runaway.conductor_resistance_ohm_per_m(20.0) == pytest.approx(4.31e-5)
    r90 = runaway.conductor_resistance_ohm_per_m(90.0)
    assert r90 == pytest.approx(4.31e-5 * (1.0 + 0.00393 * 70.0))
    lumped = runaway.lumped_critical_current(1.1351462297)
    product = 4.31e-5 * 0.00393 * 1.1351462297
    assert lumped["r20_alpha_s"] == pytest.approx(product)
    assert lumped["critical_current_a"] == pytest.approx(1.0 / math.sqrt(product))
    assert lumped["critical_current_a"] == pytest.approx(2280.5, abs=1.0)


def test_kirchhoff_profile_and_check():
    r = np.array([0.025, 0.09, 1.0])
    profile = runaway.kirchhoff_profile_radial(
        r, r_inner=0.025, r_outer=1.0, inner_temperature_c=90.0,
        outer_temperature_c=20.0, critical_temperature_c=50.0,
        k_moist_w_per_m_k=1.0, k_dry_w_per_m_k=0.4,
    )
    exact_q = 2.0 * math.pi * (0.4 * 40.0 + 1.0 * 30.0) / math.log(40.0)
    assert profile["heat_rate_w_per_m"] == pytest.approx(exact_q)
    assert profile["interface_radius_m"] == pytest.approx(0.090194, abs=1e-5)
    assert profile["temperature_c"][0] == pytest.approx(90.0)
    assert profile["temperature_c"][-1] == pytest.approx(20.0)
    check = runaway.drying_kirchhoff_check(n_cells=640)
    assert check["exact_heat_rate_w_per_m"] == pytest.approx(exact_q)
    assert check["max_temperature_error_k"] < 0.1
    assert check["flux_relative_error"] < 0.002


def test_nonlinear_pde_and_drying_results():
    grid = ct.build_cable_grid(h_fine=0.004)
    steady = runaway.solve_steady_resistance_pde(grid, 1000.0)
    assert steady["steady_exists"] is True
    assert 70.0 < steady["conductor_temperature_c"] < 85.0
    crit = runaway.critical_current_pde(grid)
    lumped = runaway.lumped_critical_current(
        ct.solve_steady_cable(grid)["thermal_resistance_k_m_per_w"]
    )
    assert crit["critical_current_a"] == pytest.approx(
        lumped["critical_current_a"], rel=0.005
    )

    results = json.loads(
        (ROOT / "results" / "runaway_results.json").read_text(encoding="utf-8")
    )
    cond = results["conductor_resistance"]
    assert abs(cond["critical_difference_analytic_vs_pde_pct"]) < 0.5
    assert 0.4 < cond["ratio_90_c_to_critical"] < 0.55
    assert results["drying"]["hysteresis_modelled"] is False
    assert 5.0 < results["drying"]["rating_loss_percent"] < 8.0
    assert results["drying"]["drying_state"]["converged"] is True
    assert "hysteresis" in results["drying"]["note"].lower()
    exact = results["drying"]["exact_kirchhoff_buried"]
    assert exact["soil_ratio_k_moist_over_k_dry"] == pytest.approx(2.5)
    assert exact["heat_rate_w_per_m"] == pytest.approx(54.04, abs=0.02)
    assert exact["rating_current_a"] == pytest.approx(991.6, abs=0.2)
    assert abs(results["drying"]["pde_minus_exact_rating_percent"]) < 0.1


def test_exact_buried_drying_kirchhoff_formula():
    data = ct.ILLUSTRATIVE_CABLE
    v = 1.0 / data["dry_soil_conductivity_factor"]
    internal = ct.analytic_internal_resistance()["total_internal_k_m_per_w"]
    external = ct.analytic_total_resistance()["external_bipolar_k_m_per_w"]
    q = (
        (90.0 - 20.0) + (v - 1.0) * (50.0 - 20.0)
    ) / (internal + v * external)
    r90 = data["conductor_r20_ohm_per_m"] * (
        1.0 + data["conductor_alpha_per_k"] * 70.0
    )
    current = math.sqrt(q / r90)
    result = runaway.exact_drying_rating_buried()
    assert result["heat_rate_w_per_m"] == pytest.approx(q)
    assert result["rating_current_a"] == pytest.approx(current)
    assert result["effective_total_resistance_k_m_per_w"] == pytest.approx(
        internal + v * external
    )
