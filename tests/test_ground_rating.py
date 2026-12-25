import json
from pathlib import Path

import numpy as np
import pytest

from pdelab import ground_rating as gr

ROOT = Path(__file__).resolve().parents[1]


def test_rating_formula_and_headroom_basics():
    resistance = gr.total_resistance_for_resistivity(1.0)
    assert resistance == pytest.approx(1.135146, abs=1e-5)
    assert gr.total_resistance_for_resistivity(2.0) == pytest.approx(
        gr.analytic_internal_resistance()["total_internal_k_m_per_w"]
        + 2.0 * (resistance
                 - gr.analytic_internal_resistance()["total_internal_k_m_per_w"])
    )
    current = gr.allowable_current(20.0, resistance)
    expected = np.sqrt(
        (90.0 - 20.0)
        / (gr.conductor_resistance_at(90.0) * resistance)
    )
    assert float(current) == pytest.approx(expected)
    assert float(gr.allowable_current(10.0, resistance)) > float(current)
    with pytest.raises(ValueError):
        gr.allowable_current(95.0, resistance)

    hourly = np.array([900.0, 1000.0, 1100.0, 1000.0])
    summary = gr.headroom_summary(hourly, 1000.0)
    assert summary["non_conservative_hours"] == 1
    assert summary["mean_allowable_a"] == pytest.approx(1000.0)
    assert summary["headroom_percent_of_fixed"] == pytest.approx(
        100.0 * (900 ** 2 + 1100 ** 2 - 2 * 1000 ** 2) / (4 * 1000 ** 2)
    )


def test_ground_rating_results():
    results = json.loads(
        (ROOT / "results" / "ground_rating_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert 18.0 < results["fixed_summer_temperature_c"] < 25.0
    assert results["base"]["hourly"]["non_conservative_hours"] == 8310
    assert results["base"]["hourly"]["headroom_percent_of_fixed"] == pytest.approx(
        13.246, abs=0.05
    )
    assert results["base"]["hourly"]["mean_gain_current_percent"] == pytest.approx(
        6.32, abs=0.05
    )
    assert len(results["fixed_assumptions"]) == 2
    fixed_15, fixed_20 = results["fixed_assumptions"]
    assert fixed_15["fixed_temperature_c"] == 15.0
    assert fixed_20["fixed_temperature_c"] == 20.0
    assert 37.0 < fixed_15["non_conservative_percent"] < 40.0
    assert 18.0 < fixed_20["non_conservative_percent"] < 20.0
    assert len(results["monthly"]) == 12
    assert len(results["sensitivity"]) == 4
    assert (
        results["sensitivity"][0]["fixed_rating_a"]
        > results["sensitivity"][-1]["fixed_rating_a"]
    )
    ratio = results["temperature_vs_resistivity"]
    assert ratio["fixed_rating_ratio_rho_0_7_to_2_5"] > ratio[
        "temperature_hourly_ratio_max_to_min"
    ]
    assert "not a rating method for real installations" in results["disclaimer"]


def test_fixed_temperature_comparison_and_gain():
    ground = np.array([10.0, 15.0, 20.0, 22.0])
    res = gr.fixed_temperature_comparison(ground, 20.0, 1.0)
    assert res["fixed_allowable_a"] == pytest.approx(
        float(gr.allowable_current(20.0, 1.0))
    )
    assert res["non_conservative_hours"] == 1
    assert res["non_conservative_percent"] == pytest.approx(25.0)
    expected_gain = 100.0 * (
        float(np.mean(gr.allowable_current(ground, 1.0)))
        / float(gr.allowable_current(20.0, 1.0)) - 1.0
    )
    assert res["mean_gain_current_percent"] == pytest.approx(expected_gain)
