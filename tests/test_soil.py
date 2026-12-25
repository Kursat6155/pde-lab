import json
from pathlib import Path

import numpy as np
import pytest

from pdelab import data, parabolic, soil

ROOT = Path(__file__).resolve().parents[1]


def test_potsdam_loading_and_regularisation():
    raw = data.load_potsdam_soil_temperature()
    assert len(raw["time"]) == 122727
    assert list(raw["missing"]) == [11, 11, 8, 0, 0]
    assert raw["time"][0] == np.datetime64("2012-01-01T00:00")
    assert raw["time"][-1] == np.datetime64("2025-12-31T23:00")
    assert raw["t005_c"][0] == pytest.approx(0.5)
    assert raw["t100_c"][-1] == pytest.approx(3.6)

    reg = soil.regularise_potsdam(raw)
    assert len(reg["time"]) == 122736
    assert int(reg["inserted_rows"][0]) == 9
    assert np.all(np.isfinite(reg["t005_c"]))
    assert np.isnan(reg["t100_c"]).sum() == 9
    assert reg["year"][0] == 2012


def test_soil_grid_and_erfc_similarity():
    faces = soil.soil_grid(top_depth=0.05, bottom_depth=15.0)
    assert faces[0] == 0.05
    assert faces[-1] == 15.0
    assert np.all(np.diff(faces) > 0)

    alpha = 5.0e-7
    dt_seconds = 5.0
    n_steps = 120
    surface = np.ones(n_steps + 1)
    faces_small = np.linspace(0.05, 2.05, 81)
    result = soil.simulate_soil_temperature(
        surface, alpha, dt_hours=dt_seconds / 3600.0,
        grid_faces=faces_small, initial_c=0.0, eval_depths=(0.20,),
    )
    assert result["n_cells"] == 80
    depth = 0.15
    exact = parabolic.erfc_similarity(
        np.array([depth]), n_steps * dt_seconds, alpha=alpha
    )[0]
    assert result["temperature_c"][-1, 0] == pytest.approx(exact, abs=0.02)


def test_annual_wave_estimates_and_results():
    raw = data.load_potsdam_soil_temperature()
    reg = soil.regularise_potsdam(raw)
    wave = soil.annual_wave_diffusivity(reg)
    assert 5e-7 < wave["alpha_from_amplitude_m2_per_s"] < 2e-6
    assert 5e-7 < wave["alpha_from_phase_m2_per_s"] < 2e-6
    assert wave["amplitude_ratio_shallow_over_deep"] > 1.0
    assert wave["phase_lag_rad"] > 0.0
    assert wave["shallow_fit"]["amplitude_c"] == pytest.approx(12.205, abs=0.01)
    assert wave["deep_fit"]["amplitude_c"] == pytest.approx(9.102, abs=0.01)
    assert wave["amplitude_ratio_shallow_over_deep"] == pytest.approx(1.341, abs=0.002)
    assert wave["phase_lag_rad"] == pytest.approx(0.285, abs=0.002)

    results = json.loads(
        (ROOT / "results" / "soil_results.json").read_text(encoding="utf-8")
    )
    fit = results["fit"]
    assert fit["fit_year"] == 2015
    assert 5e-7 < fit["alpha_m2_per_s"] < 2e-6
    for key in ("t020_c", "t050_c", "t100_c"):
        overall = results["unseen_overall"][key]
        assert overall["bias_k"] > 0.0
        assert overall["mae_k"] < results["baselines"]["day_of_year_mean"][key]["mae_k"]
        assert overall["mae_k"] < results["baselines"]["annual_harmonic"][key]["mae_k"]
        assert overall["mae_k"] < results["baselines"][
            "exponential_running_mean"
        ][key]["mae_k"]
    assert 0.30 < results["baselines"]["exponential_running_mean"]["t100_c"][
        "mae_k"
    ] < 0.40
    assert len(results["monthly_error"]["t020_c"]) == 12
    assert "share one timestamp convention" in results["data"]["timestamp_note"]
    assert len(results["unseen_per_year"]) == 10
    assert results["bottom_check"]["max_abs_difference_k"]["20_vs_15"][2] < 0.05
    assert len(results["time_step_check"]["max_abs_difference_k"]) == 3
    assert results["time_step_check"]["max_abs_difference_k"][2] < 0.01
    monthly = results["monthly_error"]
    assert monthly["t050_c"][8]["mean_error_k"] == pytest.approx(0.33, abs=0.01)
    assert monthly["t100_c"][8]["mean_error_k"] == pytest.approx(0.45, abs=0.01)
    for key in ("t020_c", "t050_c"):
        max_month = max(monthly[key], key=lambda row: row["max_abs_k"])["month"]
        assert max_month in (12, 1, 2, 3, 4)
    for shift in ("-1", "0", "1"):
        assert abs(results["timestamp_shift"][shift]["t100_c"]["mae_k"]
                   - results["unseen_overall"]["t100_c"]["mae_k"]) < 0.005


def test_exponential_running_mean_baseline_shape_and_fit():
    raw = data.load_potsdam_soil_temperature()
    reg = soil.regularise_potsdam(raw)
    em = soil.exponential_running_mean(reg["t005_c"][:48], 10.0)
    assert len(em) == 48
    assert em[0] == pytest.approx(reg["t005_c"][0])
    assert np.all(np.isfinite(em))
    train = reg["year"] <= 2015
    fit = soil.fit_exponential_running_mean_baseline(
        reg["t005_c"], reg["t100_c"], train,
    )
    assert 0.0 < fit["tau_hours"] < 24.0 * 200.0
    assert fit["time_series_c"].shape == reg["t005_c"].shape
    assert fit["train_mae_c"] > 0.0
