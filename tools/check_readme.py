#!/usr/bin/env python3
"""Verify documented tables and headline numbers against results/*.

Reads README.md and every page in docs/ and compares marked tables and headline
values with the generated files in results/. Run from the repository root.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
README = ROOT / "README.md"


def parse_marked_table(text: str, marker: str) -> list[list[str]]:
    if marker not in text:
        raise AssertionError(f"marker not found: {marker}")
    after = text.split(marker, 1)[1]
    lines = []
    started = False
    for line in after.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            lines.append(stripped)
            started = True
        elif started:
            break
    if len(lines) < 3:
        raise AssertionError(f"table after {marker} is missing or too short")
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def assert_table(text: str, marker: str, expected: list[list[str]]) -> None:
    actual = parse_marked_table(text, marker)
    if actual != expected:
        for i in range(max(len(actual), len(expected))):
            a = actual[i] if i < len(actual) else "<missing>"
            e = expected[i] if i < len(expected) else "<missing>"
            if a != e:
                raise AssertionError(
                    f"table {marker} row {i} differs:\n  doc:    {a}\n  result: {e}"
                )
        raise AssertionError(f"table {marker} shape differs")


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def expected_convergence_table() -> list[list[str]]:
    rows = [["Solver", "Expected order", "Observed order", "Finest h",
             "Finest error", "Below expected"]]
    for item in load_json("convergence.json")["entries"]:
        if item.get("order_fit", True):
            rows.append([
                item["name"].replace("_", " "),
                f"{item['expected_order']:.1f}",
                f"{item['observed_order']:.2f}",
                f"{item['h'][-1]:.4g}",
                f"{item['error'][-1]:.2e}",
                "yes" if item["below_expected"] else "no",
            ])
        else:
            rows.append([
                item["name"].replace("_", " "),
                "no order",
                "no clean order",
                f"{item['finest_grid_h']:.4g}",
                f"{item['remaining_uncertainty']:.2e} "
                f"{item['remaining_uncertainty_unit']}",
                "no",
            ])
    return rows


def expected_elliptic_table() -> list[list[str]]:
    data = load_json("elliptic_results.json")
    return [
        ["Check", "Cells / terms", "Error"],
        ["Manufactured variable conductivity", "40 x 40",
         f"{data['manufactured']['max_error']:.2e}"],
        ["Laplace sine mode on rectangle", "80 x 80",
         f"{data['laplace_rectangle_sine']['max_error']:.2e}"],
        ["Constant-top Fourier series vs off-centre points (1.2 x 0.8)",
         "999 terms / 48 x 32",
         f"{data['laplace_rectangle_constant_top']['max_error']:.2e}"],
        ["Poisson equation on disc", "80 radial cells",
         f"{data['poisson_disc']['max_error']:.2e}"],
        ["Poisson integral formula on disc", "1024 points",
         f"{data['poisson_integral_disc']['error']:.2e}"],
    ]


def expected_parabolic_table() -> list[list[str]]:
    data = load_json("parabolic_results.json")
    stab = data["explicit_stability"]
    ring = data["cn_ringing"]
    exact = data["exact_checks"]
    return [
        ["Quantity", "Value"],
        ["Explicit stability limit dt (s)", f"{stab['limit_dt']:.2e}"],
        ["Stable explicit final abs(T) max", f"{stab['stable_final_max']:.3f}"],
        ["Unstable explicit final abs(T) max", f"{stab['unstable_final_max']:.1f}"],
        ["Crank-Nicolson minimum on step", f"{ring['cn_min']:.3f}"],
        ["Implicit Euler minimum on step", f"{ring['implicit_euler_min']:.4f}"],
        ["Crank-Nicolson maximum on step", f"{ring['cn_max']:.3f}"],
        ["Separated mode error, 80 cells", f"{exact['mode_decay_error_n80']:.2e}"],
        ["Similarity erfc error, 160 cells",
         f"{exact['similarity_erfc_error_n160']:.2e}"],
        ["Periodic surface error, 96 cells",
         f"{exact['periodic_surface_error_n96']:.2e}"],
        ["Thermal phase lag at x = 1 m (rad)",
         f"{exact['periodic_surface_phase_lag_at_x1']:.3f}"],
    ]


def expected_membrane_table() -> list[list[str]]:
    data = load_json("hyperbolic_results.json")["membrane"]
    rows = [["m", "n", "Reference zero", "Numeric zero (400 cells)",
             "Error", "Frequency (Hz)"]]
    for item in data["first_modes"]:
        rows.append([
            str(item["m"]),
            str(item["n"]),
            f"{item['exact_zero']:.6f}",
            f"{item['numeric_zero']:.6f}",
            f"{item['abs_error']:.2e}",
            f"{item['frequency_hz']:.4f}",
        ])
    return rows


def expected_gibbs_table() -> list[list[str]]:
    data = load_json("hyperbolic_results.json")
    pluck = data["plucked_string"]
    wave = data["wave"]
    return [
        ["Quantity", "Value"],
        ["Gibbs limit, fraction of jump", f"{pluck['gibbs_limit_fraction']:.6f}"],
        ["Square series overshoot, 50 terms",
         f"{pluck['square_overshoot_n50']:.6f}"],
        ["Square series overshoot, 200 terms",
         f"{pluck['square_overshoot_n200']:.6f}"],
        ["Plucked slope overshoot, 20 terms",
         f"{pluck['slope_overshoot_n20']:.6f}"],
        ["Plucked slope overshoot, 200 terms",
         f"{pluck['slope_overshoot_n200']:.6f}"],
        ["Leapfrog wave error, 320 cells",
         f"{wave['error_vs_dalembert']:.2e}"],
        ["Phase-speed ratio at k = 2 pi",
         f"{wave['dispersion_phase_speed_ratio']:.5f}"],
    ]


def expected_beam_plate_table() -> list[list[str]]:
    data = load_json("beams_green_results.json")
    rows = [["Quantity", "Numeric", "Reference", "Error"]]
    names = ["beta L, mode 1", "beta L, mode 2", "beta L, mode 3"]
    for name, num, ref, err in zip(
        names,
        data["beam"]["numeric_beta_l"],
        data["beam"]["reference_beta_l"],
        data["beam"]["abs_errors"],
    ):
        rows.append([name, f"{num:.6f}", f"{ref:.6f}", f"{err:.2e}"])
    plate = data["plate"]
    rows.append([
        "Square plate coefficient q a^4 / D",
        f"{plate['coefficient']:.8f}",
        f"{plate['reference_coefficient']:.8f}",
        f"{plate['abs_error']:.2e}",
    ])
    return rows


def expected_green_table() -> list[list[str]]:
    data = load_json("beams_green_results.json")["green"]
    return [
        ["Quantity", "Value"],
        ["Half-plane boundary max abs(G)",
         f"{data['half_plane_boundary_max_abs']:.1e}"],
        ["Sample point G(0.5, 0.7)",
         f"{data['sample_point_value']:.6f}"],
        ["Line source T(r=1, t=2), q = k = alpha = 1",
         f"{data['line_source_r1_t2']:.6f}"],
        ["Exponential integral E1(1)", f"{data['exp1_at_1']:.6f}"],
    ]


def expected_cable_resistance_table() -> list[list[str]]:
    data = load_json("cable_results.json")["cable"]
    exact = data["exact"]
    approx = data["approximation"]
    numeric = data["numerical"]
    rows = [["Model", "Resistance (K m/W)", "Difference from exact (K m/W)",
             "Difference from exact (%)"]]
    for name, value in (
        ("Exact bipolar", exact),
        ("Line-source approximation ln(2u)", approx),
        ("Numerical grid solution", numeric),
    ):
        diff = value - exact
        pct = 100.0 * diff / exact
        rows.append([
            name,
            f"{value:.6f}",
            f"{diff:+.6f}",
            f"{pct:+.3f}%",
        ])
    return rows


def expected_cable_truncation_table() -> list[list[str]]:
    data = load_json("cable_results.json")["cable"]
    rows = [["Study", "Factor", "Box width (m)", "Box depth (m)",
             "Resistance (K m/W)", "Error vs large box (K m/W)"]]
    for item in data["width_study"]:
        rows.append([
            "Width",
            f"{item['width_factor_l']:g}",
            f"{item['width_m']:.1f}",
            f"{item['box_depth_m']:.1f}",
            f"{item['resistance']:.6f}",
            f"{item['error_vs_large_box']:+.2e}",
        ])
    for item in data["depth_study"]:
        rows.append([
            "Depth",
            f"{item['depth_factor_l']:g}",
            f"{item['box_width_m']:.1f}",
            f"{item['box_depth_m']:.1f}",
            f"{item['resistance']:.6f}",
            f"{item['error_vs_large_box']:+.2e}",
        ])
    return rows


def expected_sandbox_cases_table() -> list[list[str]]:
    data = load_json("cable_results.json")
    rows = [["Case", "Ambient (°C)", "Rows", "MAE (K)", "Bias (K)",
             "Max abs (K)"]]
    groups = [
        ("Insulated sides and bottom", data["cases"]["insulated"]),
        ("Sides held at ambient", data["cases"]["sides_ambient"]),
        ("Wall coefficient fitted on 40 °C", data["fit_wall"]["cases"]),
        ("Sand conductivity fitted on 40 °C", data["fit_sand_k"]["cases"]),
    ]
    for label, group in groups:
        for ambient in ("40", "3.9"):
            m = group[ambient]
            rows.append([
                label,
                ambient,
                str(m["n"]),
                f"{m['mae']:.2f}",
                f"{m['bias']:.2f}",
                f"{m['max_abs']:.2f}",
            ])
    published = data["cases"]["insulated"]
    for ambient in ("40", "3.9"):
        m = published[ambient]
        rows.append([
            "Published model column",
            ambient,
            str(m["n"]),
            f"{m['published_mae']:.2f}",
            f"{m['published_bias']:.2f}",
            f"{m['published_max_abs']:.2f}",
        ])
    return rows


def expected_fit_table() -> list[list[str]]:
    data = load_json("cable_results.json")
    wall = data["fit_wall"]["parameters"]
    sand = data["fit_sand_k"]["parameters"]
    return [
        ["Fit", "Value", "Unit", "Note"],
        ["Side wall h_w, fitted on 40 °C", f"{wall['wall_h_w_per_m2_k']:.0f}",
         "W/(m2 K)", "at upper search bound 1e4; effectively held sides"],
        ["Sand conductivity k, fitted on 40 °C", f"{sand['sand_k_w_per_m_k']:.4f}",
         "W/(m K)", "sides held at ambient; 3.9 °C held out"],
    ]


def expected_ambient_differences_table() -> list[list[str]]:
    data = load_json("cable_results.json")["ambient_differences"]
    return [
        ["Statistic", "Measured (K)", "Published model (K)"],
        ["Mean", f"{data['measured_mean_c']:.2f}", f"{data['published_mean_c']:.2f}"],
        ["Minimum", f"{data['measured_min_c']:.2f}",
         f"{data['published_min_c']:.2f}"],
        ["Maximum", f"{data['measured_max_c']:.2f}",
         f"{data['published_max_c']:.2f}"],
        ["Matched sensors", str(data["n"]), str(data["n"])],
    ]


def expected_sensitivities_table() -> list[list[str]]:
    data = load_json("cable_results.json")["sensitivities"]
    labels = {
        "width_1_56_m": "Width 1.56 m",
        "fill_depth_0_83_m": "Fill depth 0.83 m (insulated bottom)",
        "power_25_w_per_m": "Power 25.0 W/m (20 W / 0.80 m)",
        "power_34_60_w_per_m": "Power 34.6 W/m (20 W / 0.578 m)",
    }
    rows = [["Sensitivity", "Ambient (°C)", "MAE (K)", "Bias (K)",
             "Max abs (K)"]]
    for key, label in labels.items():
        for ambient in ("40", "3.9"):
            m = data[key]["cases"][ambient]
            rows.append([
                label,
                ambient,
                f"{m['mae']:.2f}",
                f"{m['bias']:.2f}",
                f"{m['max_abs']:.2f}",
            ])
    return rows


def expected_isothermal_table() -> list[list[str]]:
    data = load_json("cable_results.json")["isothermal_check"]
    rows = [["Case", "h (m)", "High-k (K m/W)", "Uniform source (K m/W)",
             "Exact", "ln(2u)"]]
    for key, label in (("deep_u16", "Deep, u = 16"),
                       ("shallow_u3", "Shallow, u = 3")):
        case = data[key]
        for point in case["points"]:
            rows.append([
                label,
                f"{point['h_fine_m']:g}",
                f"{point['high_conductivity_resistance']:.6f}",
                f"{point['uniform_source_resistance']:.6f}",
                f"{case['exact']:.6f}",
                f"{case['approximation']:.6f}",
            ])
    return rows


def expected_data_summary_table() -> list[list[str]]:
    data = load_json("cable_results.json")["data_summary"]
    return [
        ["Quantity", "Value"],
        ["Total rows", str(data["total_rows"])],
        ["Rows with use = yes", str(data["use_rows"])],
        ["Rows with use = no", str(data["unused_rows"])],
        ["Used rows at 40 °C", str(data["ambient_40_rows"])],
        ["Used rows at 3.9 °C", str(data["ambient_3_9_rows"])],
    ]


def expected_potsdam_summary_table() -> list[list[str]]:
    data = load_json("soil_results.json")["data"]
    return [
        ["Quantity", "Value"],
        ["Raw hourly rows", str(data["raw_rows"])],
        ["Regular hourly rows", str(data["regular_hours"])],
        ["Inserted rows for the missing hours", str(data["inserted_rows"])],
        ["Missing 5 cm values in raw file", str(data["missing_raw"]["t005_c"])],
        ["Missing 10 cm values in raw file", str(data["missing_raw"]["t010_c"])],
        ["Missing 20 cm values in raw file", str(data["missing_raw"]["t020_c"])],
        ["Missing 50 cm values in raw file", str(data["missing_raw"]["t050_c"])],
        ["Missing 100 cm values in raw file", str(data["missing_raw"]["t100_c"])],
        ["First timestamp", data["start"]],
        ["Last timestamp", data["end"]],
    ]


def expected_soil_fit_table() -> list[list[str]]:
    data = load_json("soil_results.json")
    fit = data["fit"]
    return [
        ["Quantity", "Value"],
        ["Fitted diffusivity (m^2/s)", f"{fit['alpha_m2_per_s']:.4e}"],
        ["2015 MAE at 100 cm (K)", f"{fit['mae_c']:.3f}"],
        ["Objective evaluations", str(fit["nfev"])],
        ["Search bounds (m^2/s)",
         f"{fit['alpha_bounds_m2_per_s'][0]:.1e} to "
         f"{fit['alpha_bounds_m2_per_s'][1]:.1e}"],
        ["Fit rows", str(fit["n_fit_rows"])],
        ["Grid cells", str(data["grid"]["n_cells"])],
    ]


def expected_soil_unseen_table() -> list[list[str]]:
    data = load_json("soil_results.json")["unseen_overall"]
    rows = [["Depth", "MAE (K)", "Bias (K)", "Max abs (K)"]]
    for key, label in (("t020_c", "20 cm"), ("t050_c", "50 cm"),
                       ("t100_c", "100 cm")):
        m = data[key]
        rows.append([
            label, f"{m['mae_k']:.3f}", f"{m['bias_k']:.3f}",
            f"{m['max_abs_k']:.2f}",
        ])
    return rows


def expected_soil_yearly_table() -> list[list[str]]:
    data = load_json("soil_results.json")["unseen_per_year"]
    rows = [["Year", "Depth", "MAE (K)", "Bias (K)", "Max abs (K)"]]
    for year_row in data:
        for key, label in (("t020_c", "20 cm"), ("t050_c", "50 cm"),
                           ("t100_c", "100 cm")):
            m = year_row[key]
            rows.append([
                str(year_row["year"]), label,
                f"{m['mae_k']:.3f}", f"{m['bias_k']:.3f}",
                f"{m['max_abs_k']:.2f}",
            ])
    return rows


def expected_soil_baselines_table() -> list[list[str]]:
    data = load_json("soil_results.json")
    overall = data["unseen_overall"]
    base = data["baselines"]
    rows = [["Depth", "Model MAE (K)", "Day-of-year MAE (K)",
             "Skill vs day-of-year", "Annual harmonic MAE (K)",
             "Skill vs harmonic", "EMA MAE (K)", "Skill vs EMA"]]
    for key, label in (("t020_c", "20 cm"), ("t050_c", "50 cm"),
                       ("t100_c", "100 cm")):
        doy = base["day_of_year_mean"][key]
        har = base["annual_harmonic"][key]
        ema = base["exponential_running_mean"][key]
        rows.append([
            label, f"{overall[key]['mae_k']:.3f}", f"{doy['mae_k']:.3f}",
            f"{doy['skill_vs_model_mae']:.3f}", f"{har['mae_k']:.3f}",
            f"{har['skill_vs_model_mae']:.3f}", f"{ema['mae_k']:.3f}",
            f"{ema['skill_vs_model_mae']:.3f}",
        ])
    return rows


def expected_soil_bottom_table() -> list[list[str]]:
    data = load_json("soil_results.json")["bottom_check"]
    rows = [["Depth", "10 m vs 15 m max diff (K)", "20 m vs 15 m max diff (K)"]]
    for i, label in enumerate(("20 cm", "50 cm", "100 cm")):
        rows.append([
            label,
            f"{data['max_abs_difference_k']['10_vs_15'][i]:.4f}",
            f"{data['max_abs_difference_k']['20_vs_15'][i]:.4f}",
        ])
    return rows


def expected_soil_timestamp_table() -> list[list[str]]:
    data = load_json("soil_results.json")["timestamp_shift"]
    rows = [["Shift (h)", "MAE 20 cm (K)", "MAE 50 cm (K)", "MAE 100 cm (K)"]]
    for shift in ("-1", "0", "1"):
        group = data[shift]
        rows.append([
            shift,
            f"{group['t020_c']['mae_k']:.4f}",
            f"{group['t050_c']['mae_k']:.4f}",
            f"{group['t100_c']['mae_k']:.4f}",
        ])
    return rows


def expected_soil_annual_wave_table() -> list[list[str]]:
    data = load_json("soil_results.json")["annual_wave"]
    fit = data["fitted_alpha_m2_per_s"]
    return [
        ["Estimate", "Value (m^2/s)", "Difference from fitted fit (%)"],
        ["Amplitude ratio, 5 to 100 cm",
         f"{data['alpha_from_amplitude_m2_per_s']:.3e}",
         f"{100 * data['relative_difference_amplitude']:+.1f}"],
        ["Phase lag, 5 to 100 cm",
         f"{data['alpha_from_phase_m2_per_s']:.3e}",
         f"{100 * data['relative_difference_phase']:+.1f}"],
        ["Fitted on 2015 at 100 cm", f"{fit:.3e}", "0.0"],
    ]


def expected_ground_headroom_table() -> list[list[str]]:
    data = load_json("ground_rating_results.json")
    base = data["base"]
    hourly = base["hourly"]
    daily = base["daily"]
    return [
        ["Quantity", "Value"],
        ["Fixed summer ground temperature (°C)",
         f"{data['fixed_summer_temperature_c']:.2f}"],
        ["Fixed summer rating (A)", f"{base['fixed_rating_a']:.1f}"],
        ["Hourly mean allowable current (A)", f"{hourly['mean_allowable_a']:.1f}"],
        ["Hourly minimum allowable current (A)", f"{hourly['min_allowable_a']:.1f}"],
        ["Hourly maximum allowable current (A)", f"{hourly['max_allowable_a']:.1f}"],
        ["Mean gain in allowable current (%)",
         f"{hourly['mean_gain_current_percent']:.2f}"],
        ["Mean gain in I^2, permissible heat (% of fixed I^2 h)",
         f"{hourly['headroom_percent_of_fixed']:.2f}"],
        ["Non-conservative hours",
         f"{hourly['non_conservative_hours']} ({hourly['non_conservative_percent']:.2f} %)"],
        ["Daily mean allowable current (A)", f"{daily['mean_daily_allowable_a']:.1f}"],
        ["Non-conservative days", str(daily["non_conservative_days"])],
    ]


def expected_ground_monthly_table() -> list[list[str]]:
    full = load_json("ground_rating_results.json")
    data = full["monthly"]
    daily = {row["month"]: row for row in full["base"]["monthly_daily"]}
    rows = [["Month", "Mean ground (°C)", "Mean allowable (A)",
             "Min allowable (A)", "Max allowable (A)",
             "Daily mean allowable (A)", "Hours below fixed"]]
    for item in data:
        rows.append([
            str(item["month"]),
            f"{item['ground_mean_c']:.2f}",
            f"{item['allowable_mean_a']:.1f}",
            f"{item['allowable_min_a']:.1f}",
            f"{item['allowable_max_a']:.1f}",
            f"{daily[item['month']]['daily_mean_allowable_a']:.1f}",
            str(item["non_conservative_hours"]),
        ])
    return rows


def expected_ground_sensitivity_table() -> list[list[str]]:
    data = load_json("ground_rating_results.json")["sensitivity"]
    rows = [["Soil resistivity (K m/W)", "Total resistance (K m/W)",
             "Fixed rating (A)", "Hourly mean (A)", "Hourly min (A)",
             "Hourly max (A)", "Gain in I^2 (% of fixed I^2 h)",
             "Hours below fixed"]]
    for item in data:
        rows.append([
            f"{item['soil_resistivity_k_m_per_w']:g}",
            f"{item['total_resistance_k_m_per_w']:.4f}",
            f"{item['fixed_rating_a']:.1f}",
            f"{item['hourly_mean_a']:.1f}",
            f"{item['hourly_min_a']:.1f}",
            f"{item['hourly_max_a']:.1f}",
            f"{item['headroom_percent_of_fixed']:.2f}",
            str(item["non_conservative_hours"]),
        ])
    return rows


def expected_ground_fixed_assumptions_table() -> list[list[str]]:
    data = load_json("ground_rating_results.json")["fixed_assumptions"]
    rows = [[
        "Fixed ground temperature (°C)", "Fixed rating (A)",
        "Mean gain in current (%)", "Non-conservative hours",
        "Non-conservative (%)",
    ]]
    for item in data:
        rows.append([
            f"{item['fixed_temperature_c']:.0f}",
            f"{item['fixed_rating_a']:.1f}",
            f"{item['mean_gain_current_percent']:.2f}",
            str(item["non_conservative_hours"]),
            f"{item['non_conservative_percent']:.2f}",
        ])
    return rows


def expected_cable_assumptions_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["inputs"]
    return [
        ["Assumption", "Value", "Unit"],
        ["Conductor area", f"{data['conductor_area_m2']:.1e}", "m2"],
        ["Conductor resistance at 20 °C", f"{data['conductor_r20_ohm_per_m']:.3e}", "ohm/m"],
        ["Conductor resistance coefficient", f"{data['conductor_alpha_per_k']:.5f}", "1/K"],
        ["Conductor outer radius", f"{data['conductor_outer_radius_m']:.5f}", "m"],
        ["Insulation outer radius", f"{data['insulation_outer_radius_m']:.4f}", "m"],
        ["Sheath outer radius", f"{data['sheath_outer_radius_m']:.4f}", "m"],
        ["Conductor conductivity", f"{data['conductor_conductivity_w_per_m_k']:.0f}", "W/(m K)"],
        ["Insulation conductivity", f"{data['insulation_conductivity_w_per_m_k']:.3f}", "W/(m K)"],
        ["Sheath conductivity", f"{data['sheath_conductivity_w_per_m_k']:.2f}", "W/(m K)"],
        ["Soil conductivity", f"{data['soil_conductivity_w_per_m_k']:.2f}", "W/(m K)"],
        ["Conductor volumetric heat capacity",
         f"{data['conductor_capacity_j_per_m3_k']:.2e}", "J/(m3 K)"],
        ["Insulation volumetric heat capacity",
         f"{data['insulation_capacity_j_per_m3_k']:.2e}", "J/(m3 K)"],
        ["Sheath volumetric heat capacity",
         f"{data['sheath_capacity_j_per_m3_k']:.2e}", "J/(m3 K)"],
        ["Soil volumetric heat capacity", f"{data['soil_capacity_j_per_m3_k']:.2e}", "J/(m3 K)"],
        ["Burial depth to axis", f"{data['depth_m']:.2f}", "m"],
        ["Soil resistivity", f"{data['soil_resistivity_k_m_per_w']:.2f}", "K m/W"],
        ["Maximum conductor temperature", f"{data['maximum_conductor_temperature_c']:.0f}", "°C"],
        ["Reference ground temperature", f"{data['reference_ground_temperature_c']:.0f}", "°C"],
        ["Critical soil temperature", f"{data['soil_critical_temperature_c']:.0f}", "°C"],
        ["Dry soil conductivity factor", f"{data['dry_soil_conductivity_factor']:.1f}", "-"],
        ["Spacing", data["spacing"], "-"],
        ["Dielectric losses", data["dielectric_losses"], "-"],
        ["Screen and sheath losses", data["screen_and_sheath_losses"], "-"],
    ]


def expected_cable_line_source_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["line_source_verification"]
    rows = [["Time (h)", "Numeric (K m/W)", "Exact (K m/W)",
             "Max probe error (K m/W)", "Relative error"]]
    for item in data["checkpoints"]:
        rows.append([
            f"{item['time_hours']:.1f}",
            f"{item['numeric_mean_k_m_per_w']:.6f}",
            f"{item['exact_mean_k_m_per_w']:.6f}",
            f"{item['max_probe_abs_error_k_m_per_w']:.2e}",
            f"{item['relative_error']:.2e}",
        ])
    return rows


def expected_cable_steady_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["steady_comparison"]
    return [
        ["Quantity", "Value (K m/W)", "Difference (%)"],
        ["2D PDE total resistance", f"{data['pde_total_k_m_per_w']:.6f}",
         f"{data['total_relative_error_pct']:+.3f}"],
        ["Analytic total (layers + bipolar)", f"{data['analytic_total_k_m_per_w']:.6f}", "0"],
        ["Analytic internal layers", f"{data['analytic_internal_k_m_per_w']:.6f}", "-"],
        ["Analytic external bipolar", f"{data['analytic_external_bipolar_k_m_per_w']:.6f}", "-"],
        ["PDE external estimate", f"{data['pde_external_estimate_k_m_per_w']:.6f}",
         f"{data['external_relative_error_pct']:+.3f}"],
    ]


def expected_cable_step_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["step_response"]["selected"]
    rows = [["Time (h)", "Step response (K m/W)"]]
    for item in data:
        rows.append([str(item["time_hours"]),
                     f"{item['response_k_m_per_w']:.6f}"])
    return rows


def expected_cable_step_study_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["step_response"][
        "time_step_study"
    ]
    rows = [["Scheme", "1 h", "2 h", "4 h", "8 h", "12 h", "24 h",
             "Max relative error, first 24 h (%)"]]
    labels = [
        ("uniform_1h", "uniform 1 h"),
        ("uniform_0.25h", "uniform 1/4 h"),
        ("uniform_0.0625h", "uniform 1/16 h"),
        ("adaptive_coarse", "adaptive, twice step size"),
        ("adaptive_production", "adaptive production"),
    ]
    for key, label in labels:
        item = data[key]
        row = [label]
        for hour in ("1", "2", "4", "8", "12", "24"):
            row.append(f"{item['selected'][hour]:.6f}")
        row.append(f"{100.0 * item['max_relative_error_first_24h']:.2f}")
        rows.append(row)
    return rows


def expected_line_source_cause_table() -> list[list[str]]:
    study = load_json("cable_transient_results.json")[
        "line_source_verification"
    ]["cause_study"]
    rows = [[
        "Variation", "Description", "Cells", "Steady mean (K m/W)",
        "Change or bias (K m/W)",
    ]]
    rows.append([
        "Coarser grid", "h = 3 mm, window 30 mm, growth 1.18",
        "9646",
        f"{study['original_grid_steady_mean_k_m_per_w']:.6f}",
        "+0.000000",
    ])
    rows.append([
        "Bilinear interpolation", "exact log field at probe points", "-", "-",
        f"{study['bilinear_interpolation_bias_k_m_per_w']:+.6f}",
    ])
    labels = {
        "finer_source_grid": "finer source grid",
        "slower_stretching": "slower stretching",
        "wider_fine_window": "wider fine window",
        "smaller_source_disc": "smaller source disc",
        "larger_box": "larger box",
    }
    for key, label in labels.items():
        item = study["variations"][key]
        rows.append([
            label, item["description"], str(item["n_cells"]),
            f"{item['steady_mean_k_m_per_w']:.6f}",
            f"{item['change_from_original_k_m_per_w']:+.6f}",
        ])
    improved_change = (
        study["improved_grid_steady_mean_k_m_per_w"]
        - study["original_grid_steady_mean_k_m_per_w"]
    )
    rows.append([
        "Improved grid", "h = 4 mm, window 60 mm, growth 1.12, box 30 x 20 m",
        "16008", f"{study['improved_grid_steady_mean_k_m_per_w']:.6f}",
        f"{improved_change:+.6f}",
    ])
    return rows


def expected_cable_daily_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["daily_cycle"]
    return [
        ["Quantity", "Value"],
        ["Mean squared daily load factor", f"{data['mean_squared_load_factor']:.4f}"],
        ["Periodic peak rise per W/m (K m/W)",
         f"{data['periodic_peak_rise_k_m_per_w']:.6f}"],
        ["Peak end-of-hour rise (K m/W)",
         f"{data['peak_end_of_hour_rise_k_m_per_w']:.6f}"],
        ["Peak inside-hour rise (K m/W)",
         f"{data['peak_inside_hours_rise_k_m_per_w']:.6f}"],
        ["Peak time (h)", f"{data['peak_phase_hour']:.1f}"],
        ["Steady rise at the same peak current (K m/W)",
         f"{data['steady_rise_k_m_per_w']:.6f}"],
        ["Peak-to-steady ratio", f"{data['peak_to_steady_ratio']:.4f}"],
        ["Cyclic rating factor", f"{data['cyclic_rating_factor']:.4f}"],
        ["Steady temperature at same peak current (°C)",
         f"{data['steady_temperature_at_same_peak_current_c']:.2f}"],
        ["Reduction from steady to cyclic peak (K)",
         f"{data['steady_minus_cyclic_peak_k']:.2f}"],
        ["Superposition max difference (K m/W)",
         f"{data['superposition_check']['max_abs_difference_k_m_per_w']:.2e}"],
        ["Periodic peak time-step error (K m/W)",
         f"{data['peak_time_step_error_k_m_per_w']:.2e}"],
    ]


def expected_cable_emergency_table() -> list[list[str]]:
    data = load_json("cable_transient_results.json")["emergency_overload"]
    rows = [["Overload fraction", "Time to 90 °C (h)", "Coarse time (h)",
             "Time-step error (h)", "T at 0.5 h (°C)", "T at 1 h (°C)"]]
    for item in data["cases"]:
        rows.append([
            f"{item['overload_fraction']:.1f}",
            f"{item['time_to_limit_hours']:.3f}",
            f"{item['time_to_limit_coarse_hours']:.3f}",
            f"{item['time_step_error_hours']:.4f}",
            f"{item['temperature_at_0_5h_c']:.1f}",
            f"{item['temperature_at_1h_c']:.1f}",
        ])
    return rows


def expected_runaway_critical_table() -> list[list[str]]:
    data = load_json("runaway_results.json")
    cond = data["conductor_resistance"]
    return [
        ["Quantity", "Value"],
        ["R20 (ohm/m)", f"{cond['r20_ohm_per_m']:.3e}"],
        ["alpha (1/K)", f"{cond['alpha_per_k']:.5f}"],
        ["R at 90 °C (ohm/m)", f"{cond['r90_ohm_per_m']:.3e}"],
        ["Critical current, lumped with analytic S (A)",
         f"{cond['lumped_analytic']['critical_current_a']:.1f}"],
        ["Critical current, lumped with PDE S (A)",
         f"{cond['lumped_pde_resistance']['critical_current_a']:.1f}"],
        ["Critical current, PDE linear system (A)",
         f"{cond['pde_critical']['critical_current_a']:.1f}"],
        ["Difference analytic vs PDE (%)",
         f"{cond['critical_difference_analytic_vs_pde_pct']:+.3f}"],
        ["Current at 90 °C (A)", f"{cond['current_at_90_c_A']:.1f}"],
        ["Ratio 90 °C current to critical",
         f"{cond['ratio_90_c_to_critical']:.3f}"],
    ]


def expected_runaway_kirchhoff_table() -> list[list[str]]:
    data = load_json("runaway_results.json")["kirchhoff_check"]
    return [
        ["Quantity", "Value"],
        ["Radial cells", str(data["n_cells"])],
        ["Exact heat rate (W/m)", f"{data['exact_heat_rate_w_per_m']:.2f}"],
        ["Numerical boundary flux (W/m)",
         f"{data['numerical_boundary_flux_w_per_m']:.2f}"],
        ["Flux relative error (%)", f"{100 * data['flux_relative_error']:.3f}"],
        ["Maximum temperature error (K)",
         f"{data['max_temperature_error_k']:.3f}"],
        ["Interface radius (m)", f"{data['interface_radius_m']:.4f}"],
    ]


def expected_runaway_drying_table() -> list[list[str]]:
    data = load_json("runaway_results.json")["drying"]
    state = data["drying_state"]
    return [
        ["Quantity", "Value"],
        ["Critical soil temperature (°C)",
         f"{data['soil_critical_temperature_c']:.0f}"],
        ["Moist soil conductivity (W/(m K))",
         f"{data['k_moist_w_per_m_k']:.2f}"],
        ["Dry soil conductivity (W/(m K))",
         f"{data['k_dry_w_per_m_k']:.2f}"],
        ["Moist-soil rating at 90 °C (A)", f"{data['moist_rating_a']:.1f}"],
        ["Two-zone drying rating at 90 °C (A)", f"{data['drying_rating_a']:.1f}"],
        ["Rating loss (%)", f"{data['rating_loss_percent']:.2f}"],
        ["Dry area (m2)", f"{state['dry_area_m2']:.4f}"],
        ["Equivalent dry radius (m)",
         f"{state['dry_equivalent_radius_m']:.4f}"],
        ["Exact Kirchhoff heat rate (W/m)",
         f"{data['exact_kirchhoff_buried']['heat_rate_w_per_m']:.2f}"],
        ["Exact Kirchhoff rating at 90 °C (A)",
         f"{data['exact_kirchhoff_buried']['rating_current_a']:.1f}"],
        ["PDE minus exact rating (%)",
         f"{data['pde_minus_exact_rating_percent']:+.3f}"],
        ["Hysteresis modelled", "no" if not data["hysteresis_modelled"] else "yes"],
    ]


def check_marked_tables() -> None:
    texts = {
        "00": (DOCS / "00_basics.md").read_text(encoding="utf-8"),
        "01": (DOCS / "01_elliptic.md").read_text(encoding="utf-8"),
        "02": (DOCS / "02_parabolic.md").read_text(encoding="utf-8"),
        "03": (DOCS / "03_hyperbolic.md").read_text(encoding="utf-8"),
        "04": (DOCS / "04_beams_plates_green.md").read_text(encoding="utf-8"),
        "05": (DOCS / "05_buried_cable.md").read_text(encoding="utf-8"),
        "06": (DOCS / "06_real_ground.md").read_text(encoding="utf-8"),
        "07": (DOCS / "07_loading_in_time.md").read_text(encoding="utf-8"),
        "08": (DOCS / "08_when_it_becomes_nonlinear.md").read_text(encoding="utf-8"),
        "data": (DOCS / "data.md").read_text(encoding="utf-8"),
    }
    for key in ("00", "01", "02", "03", "04", "05", "06", "07", "08", "data"):
        assert "## Exercises" in texts[key], key
        assert "<summary>Short answers</summary>" in texts[key], key
    api_text = (DOCS / "api.md").read_text(encoding="utf-8")
    assert "API" in api_text or "api" in api_text
    assert "## Exercises" in api_text
    assert "<summary>Short answers</summary>" in api_text
    assert_table(texts["00"], "<!-- table:convergence -->",
                 expected_convergence_table())
    assert_table(texts["01"], "<!-- table:elliptic_checks -->",
                 expected_elliptic_table())
    assert_table(texts["02"], "<!-- table:parabolic_checks -->",
                 expected_parabolic_table())
    assert_table(texts["03"], "<!-- table:membrane_modes -->",
                 expected_membrane_table())
    assert_table(texts["03"], "<!-- table:gibbs -->", expected_gibbs_table())
    assert_table(texts["04"], "<!-- table:beam_plate -->",
                 expected_beam_plate_table())
    assert_table(texts["04"], "<!-- table:green -->", expected_green_table())
    assert_table(texts["05"], "<!-- table:cable_resistance -->",
                 expected_cable_resistance_table())
    assert_table(texts["05"], "<!-- table:cable_truncation -->",
                 expected_cable_truncation_table())
    assert_table(texts["05"], "<!-- table:isothermal_check -->",
                 expected_isothermal_table())
    assert_table(texts["05"], "<!-- table:sandbox_cases -->",
                 expected_sandbox_cases_table())
    assert_table(texts["05"], "<!-- table:fit_parameters -->",
                 expected_fit_table())
    assert_table(texts["05"], "<!-- table:ambient_differences -->",
                 expected_ambient_differences_table())
    assert_table(texts["05"], "<!-- table:sensitivities -->",
                 expected_sensitivities_table())
    assert_table(texts["data"], "<!-- table:data_summary -->",
                 expected_data_summary_table())
    assert_table(texts["data"], "<!-- table:potsdam_data_summary -->",
                 expected_potsdam_summary_table())
    assert_table(texts["06"], "<!-- table:soil_fit -->",
                 expected_soil_fit_table())
    assert_table(texts["06"], "<!-- table:soil_unseen -->",
                 expected_soil_unseen_table())
    assert_table(texts["06"], "<!-- table:soil_yearly -->",
                 expected_soil_yearly_table())
    assert_table(texts["06"], "<!-- table:soil_baselines -->",
                 expected_soil_baselines_table())
    assert_table(texts["06"], "<!-- table:soil_bottom -->",
                 expected_soil_bottom_table())
    assert_table(texts["06"], "<!-- table:soil_timestamp -->",
                 expected_soil_timestamp_table())
    assert_table(texts["06"], "<!-- table:soil_annual_wave -->",
                 expected_soil_annual_wave_table())
    assert_table(texts["06"], "<!-- table:ground_headroom -->",
                 expected_ground_headroom_table())
    assert_table(texts["06"], "<!-- table:ground_monthly -->",
                 expected_ground_monthly_table())
    assert_table(texts["06"], "<!-- table:ground_fixed_assumptions -->",
                 expected_ground_fixed_assumptions_table())
    assert_table(texts["06"], "<!-- table:ground_sensitivity -->",
                 expected_ground_sensitivity_table())
    assert_table(texts["07"], "<!-- table:cable_assumptions -->",
                 expected_cable_assumptions_table())
    assert_table(texts["07"], "<!-- table:cable_line_source -->",
                 expected_cable_line_source_table())
    assert_table(texts["07"], "<!-- table:cable_steady -->",
                 expected_cable_steady_table())
    assert_table(texts["07"], "<!-- table:cable_step -->",
                 expected_cable_step_table())
    assert_table(texts["07"], "<!-- table:cable_step_study -->",
                 expected_cable_step_study_table())
    assert_table(texts["07"], "<!-- table:line_source_cause -->",
                 expected_line_source_cause_table())
    assert_table(texts["07"], "<!-- table:cable_daily -->",
                 expected_cable_daily_table())
    assert_table(texts["07"], "<!-- table:cable_emergency -->",
                 expected_cable_emergency_table())
    assert_table(texts["08"], "<!-- table:runaway_critical -->",
                 expected_runaway_critical_table())
    assert_table(texts["08"], "<!-- table:runaway_kirchhoff -->",
                 expected_runaway_kirchhoff_table())
    assert_table(texts["08"], "<!-- table:runaway_drying -->",
                 expected_runaway_drying_table())
    readme_text = README.read_text(encoding="utf-8")
    assert "<!-- table:" not in readme_text


def check_headline_numbers() -> None:
    readme = " ".join(README.read_text(encoding="utf-8").split())
    doc00 = " ".join((DOCS / "00_basics.md").read_text(encoding="utf-8").split())
    doc01 = " ".join((DOCS / "01_elliptic.md").read_text(encoding="utf-8").split())
    doc02 = " ".join((DOCS / "02_parabolic.md").read_text(encoding="utf-8").split())
    doc03 = " ".join((DOCS / "03_hyperbolic.md").read_text(encoding="utf-8").split())
    doc04 = " ".join((DOCS / "04_beams_plates_green.md").read_text(encoding="utf-8").split())
    doc05 = " ".join((DOCS / "05_buried_cable.md").read_text(encoding="utf-8").split())
    doc06 = " ".join((DOCS / "06_real_ground.md").read_text(encoding="utf-8").split())
    doc07 = " ".join((DOCS / "07_loading_in_time.md").read_text(encoding="utf-8").split())
    doc08 = " ".join((DOCS / "08_when_it_becomes_nonlinear.md").read_text(encoding="utf-8").split())
    doc_data = " ".join((DOCS / "data.md").read_text(encoding="utf-8").split())
    doc_api = " ".join((DOCS / "api.md").read_text(encoding="utf-8").split())

    cable = load_json("cable_results.json")
    soil_results = load_json("soil_results.json")
    transient = load_json("cable_transient_results.json")
    runaway = load_json("runaway_results.json")
    ground = load_json("ground_rating_results.json")
    case1_40 = cable["cases"]["insulated"]["40"]["mae"]
    case2_40 = cable["cases"]["sides_ambient"]["40"]["mae"]
    case2_39 = cable["cases"]["sides_ambient"]["3.9"]["mae"]
    cable_exact = cable["cable"]["exact"]
    cable_numeric = cable["cable"]["numerical"]
    grid_unc = cable["grid_uncertainty"]["by_boundary"]["sides_ambient"]["max_abs_k"]
    soil_mae_100 = soil_results["unseen_overall"]["t100_c"]["mae_k"]
    soil_alpha = soil_results["fit"]["alpha_m2_per_s"]
    checks = [
        (readme, f"{case1_40:.2f} K", "README insulated MAE 40 °C"),
        (readme, f"{case2_40:.2f} K", "README held-side MAE 40 °C"),
        (readme, f"{case2_39:.2f} K", "README held-side MAE 3.9 °C"),
        (readme, f"about {case1_40 - case2_40:.0f} K of error", "README lesson in K"),
        (readme, "not a claim to be the first or the only", "priority wording"),
        (readme, "8.949 %", "Gibbs value"),
        (readme, "2.404826", "first Bessel zero"),
        (readme, "1.875104", "first beam root"),
        (readme, "0.00406235", "plate coefficient"),
        (readme, f"{cable_exact:.6f}", "exact cable resistance"),
        (readme, f"{cable_numeric:.6f}", "numeric cable resistance"),
        (readme, "docs/img/sandbox_temperature.png", "key figure"),
        (readme, "docs/img/convergence.png", "convergence figure"),
        (readme, "docs/img/soil_temperature.png", "soil figure"),
        (readme, "tools/check_readme.py", "check script mention"),
        (readme, "data/raw", "raw data mention"),
        (readme, "python3 -m venv .venv", "development install"),
        (readme, "pip install git+https://github.com/Kursat6155/pde-lab", "install"),
        (readme, "Kürşat Deniz", "author"),
        (readme, "https://github.com/Kursat6155", "author github"),
        (readme, "https://kursatdeniz.me", "author website"),
        (readme, "docs/06_real_ground.md", "reading path soil"),
        (readme, "Potsdam", "README Potsdam result"),
        (readme, f"{soil_mae_100:.3f} K", "README soil MAE 100 cm"),
        (readme, "0.336 K", "README fair EMA baseline"),
        (readme, "6.3 %", "README mean current gain"),
        (readme, "21.3 °C", "README fixed summer temperature"),
        (readme, "1049 A", "README fixed rating"),
        (readme, "not a rating method for real installations", "README rating caveat"),
        (doc00, "finite volume", "basics finite volume"),
        (doc00, "Dirichlet", "basics Dirichlet"),
        (doc00, "Neumann", "basics Neumann"),
        (doc00, "Robin", "basics Robin"),
        (doc00, "elliptic", "basics classification"),
        (doc00, "parabolic", "basics classification"),
        (doc00, "hyperbolic", "basics hyperbolicity"),
        (doc00, "tolerance of $0.1$", "convergence tolerance"),
        (doc01, "manufactured", "elliptic manufactured"),
        (doc01, "harmonic", "elliptic harmonic faces"),
        (doc01, "Poisson", "elliptic Poisson"),
        (doc02, "explicit", "parabolic explicit"),
        (doc02, "Crank-Nicolson", "parabolic Crank-Nicolson"),
        (doc02, "erfc", "parabolic erfc"),
        (doc02, "phase lag", "parabolic phase lag"),
        (doc03, "d'Alembert", "hyperbolic d'Alembert"),
        (doc03, "leapfrog", "hyperbolic leapfrog"),
        (doc03, "8.949", "hyperbolic Gibbs"),
        (doc03, "characteristics", "hyperbolic characteristics"),
        (doc03, "reflections", "characteristics reflections"),
        (doc04, "clamped-free", "beam page"),
        (doc04, "simply supported", "plate page"),
        (doc04, "exponential integral", "green line source"),
        (doc05, "bipolar", "cable exact"),
        (doc05, "held", "sandbox held sides"),
        (doc05, "0.83 m", "implied fill depth"),
        (doc05, "isothermal", "isothermal cable surface"),
        (doc05, f"{grid_unc:.2f} K", "grid uncertainty token"),
        (doc06, "Potsdam", "soil page Potsdam"),
        (doc06, "thermal diffusivity", "soil fit parameter"),
        (doc06, "spin-up", "soil spin-up"),
        (doc06, "day-of-year", "soil baseline"),
        (doc06, "timestamp", "soil timestamp shift"),
        (doc06, "not a rating method", "fixed temperature caveat"),
        (doc06, "21.31 °C", "fixed summer in docs"),
        (doc06, "13.25", "ground headroom"),
        (doc07, "line source", "cable transient line source"),
        (doc07, "exponential integral", "cable transient E1"),
        (doc07, "cyclic rating factor", "cable cyclic rating"),
        (doc07, "superposition", "cable superposition"),
        (doc07, "emergency", "cable emergency overload"),
        (doc07, "illustrative", "illustrative cable data"),
        (doc07, "Dielectric", "loss assumptions"),
        (doc08, "Kirchhoff", "drying Kirchhoff transform"),
        (doc08, "critical current", "runaway critical current"),
        (doc08, "hysteresis", "drying hysteresis"),
        (doc08, "90 °C", "insulation limit"),
        (doc_data, "CC BY 4.0", "data licence"),
        (doc_data, "Energies", "data journal"),
        (doc_data, "T25", "omitted sensor"),
        (doc_data, "T09", "flagged sensor"),
        (doc_data, "repeated", "repeated measurement wording"),
        (doc_data, "3987", "Potsdam station"),
        (doc_data, "Deutscher Wetterdienst", "Potsdam source"),
        (doc_data, "YYYYMMDDHH24", "DWD timestamp format"),
        (doc_api, "solve_poisson", "elliptic API"),
        (doc_api, "solve_heat_2d", "parabolic API"),
        (doc_api, "leapfrog_1d", "hyperbolic API"),
        (doc_api, "simply_supported_square_plate_deflection", "beams API"),
        (doc_api, "line_source_temperature", "green API"),
        (doc_api, "solve_buried_cable", "cable API"),
        (doc_api, "solve_sandbox_temperature", "sandbox API"),
        (doc_api, "load_sandbox_measurements", "data API"),
        (doc_api, "load_potsdam_soil_temperature", "Potsdam data API"),
        (doc_api, "simulate_soil_temperature", "soil API"),
        (doc_api, "critical_current_pde", "runaway API"),
        (doc_api, "drying_kirchhoff_check", "drying API"),
        (doc_api, "solve_transient_cable", "transient cable API"),
        (doc_api, "allowable_current", "ground rating API"),
    ]
    for text, token, label in checks:
        if token not in text:
            raise AssertionError(f"missing checked value ({label}): {token!r}")

    # Derived consistency checks.
    assert cable["data_summary"]["use_rows"] == 30
    assert cable["data_summary"]["total_rows"] == 34
    assert cable["cases"]["insulated"]["40"]["mae"] > 30.0
    assert cable["cases"]["sides_ambient"]["40"]["mae"] < 5.0
    assert 0.0 < cable["cable"]["exact"] < cable["cable"]["numerical"] < 0.6
    assert abs(cable["cable"]["numerical"] - cable["cable"]["approximation"]) < 0.002
    assert cable["fit_wall"]["parameters"]["at_upper_bound"] is True
    assert 0.25 < cable["fit_sand_k"]["parameters"]["sand_k_w_per_m_k"] < 0.4
    assert abs(cable["hand_energy_balance"]["total_power_w_per_m"] - 60.0) < 1e-12
    assert abs(cable["hand_energy_balance"]["mean_top_surface_rise_k"] - 3.9215686) < 1e-5
    assert cable["ambient_differences"]["n"] == 13
    assert cable["grid_uncertainty"]["by_boundary"]["sides_ambient"]["max_abs_k"] < 0.3
    iso = cable["isothermal_check"]
    assert iso["shallow_u3"]["approximation"] - iso["shallow_u3"]["exact"] > 0.003
    for key in ("deep_u16", "shallow_u3"):
        pts = iso[key]["points"]
        assert abs(pts[-1]["high_conductivity_minus_exact"]) < abs(
            pts[0]["high_conductivity_minus_exact"]
        )
    assert "fill_depth_0_83_m" in cable["sensitivities"]
    assert "bottom_1_06_m_below_surface" not in cable["sensitivities"]

    conv = load_json("convergence.json")["entries"]
    assert len(conv) == 18
    flagged = [
        item for item in conv
        if item.get("order_fit", True) and item["below_expected"]
    ]
    assert len(flagged) == 1
    assert flagged[0]["name"] == "green_line_source_exponential_integral"
    assert "origin" in flagged[0]["note"].lower() or "source" in flagged[0]["note"].lower()
    assert all(
        not item["note"] for item in conv
        if item.get("order_fit", True) and not item["below_expected"]
    )
    names = {item["name"]: item for item in conv}
    assert abs(names["elliptic_laplace_rectangle_fourier"]["observed_order"] - 1.97) < 0.02
    assert names["elliptic_laplace_rectangle_fourier"]["below_expected"] is False
    assert names["parabolic_2d_mode_crank_nicolson"]["below_expected"] is False
    for irregular in ("sandbox_grid_refinement",
                      "cable_layered_steady_resistance",
                      "runaway_conductor_resistance_pde"):
        item = names[irregular]
        assert item["order_fit"] is False
        assert item["remaining_uncertainty"] > 0.0
        assert "no clean order" in item["note"]
    assert names["sandbox_grid_refinement"]["remaining_uncertainty_unit"] == "K"
    for new_name in ("soil_half_space_erfc",
                     "cable_layered_steady_resistance",
                     "runaway_conductor_resistance_pde"):
        assert new_name in names

    assert soil_results["data"]["raw_rows"] == 122727
    assert soil_results["data"]["regular_hours"] == 122736
    assert soil_results["data"]["inserted_rows"] == 9
    assert soil_results["data"]["missing_raw"]["t100_c"] == 0
    assert 5e-7 < soil_alpha < 2e-6
    assert soil_results["fit"]["fit_year"] == 2015
    assert soil_results["unseen_overall"]["t100_c"]["mae_k"] < 0.5
    for key in ("t020_c", "t050_c", "t100_c"):
        m = soil_results["unseen_overall"][key]
        assert m["bias_k"] > 0.0
        assert m["mae_k"] < soil_results["baselines"]["day_of_year_mean"][key]["mae_k"]
        assert m["mae_k"] < soil_results["baselines"]["annual_harmonic"][key]["mae_k"]
        assert m["mae_k"] < soil_results["baselines"]["exponential_running_mean"][key]["mae_k"]
    assert len(soil_results["unseen_per_year"]) == 10
    assert soil_results["bottom_check"]["max_abs_difference_k"]["20_vs_15"][2] < 0.05
    assert soil_results["time_step_check"]["max_abs_difference_k"][2] < 0.01
    for shift in ("-1", "0", "1"):
        assert abs(soil_results["timestamp_shift"][shift]["t100_c"]["mae_k"]
                   - soil_results["unseen_overall"]["t100_c"]["mae_k"]) < 0.005
    wave = soil_results["annual_wave"]
    for est in ("alpha_from_amplitude_m2_per_s", "alpha_from_phase_m2_per_s"):
        assert abs(wave[est] - soil_alpha) / soil_alpha < 0.1

    line = transient["line_source_verification"]
    assert line["max_relative_error"] < 0.02
    assert len(line["checkpoints"]) == 6
    cause = line["cause_study"]
    assert abs(cause["original_excess_over_exact_k_m_per_w"] - 0.00157) < 1e-4
    assert cause["variations"]["slower_stretching"]["change_from_original_k_m_per_w"] < -0.0005
    assert abs(cause["variations"]["smaller_source_disc"]["change_from_original_k_m_per_w"]) < 1e-5
    assert line["time_step_study"]["max_abs_difference_k_m_per_w"] < 0.005
    assert transient["step_response"]["time_step_study"][
        "adaptive_coarse"]["max_relative_error_first_24h"
    ] < 0.005
    assert abs(transient["steady_comparison"]["total_relative_error_pct"]) < 0.5
    assert abs(transient["steady_comparison"]["external_relative_error_pct"]) < 0.5
    assert 1.05 < transient["daily_cycle"]["cyclic_rating_factor"] < 1.12
    assert transient["daily_cycle"]["superposition_check"][
        "max_abs_difference_k_m_per_w"
    ] < 1e-10
    times = [c["time_to_limit_hours"] for c in
             transient["emergency_overload"]["cases"]]
    assert 1.0 < times[0] < 1.5
    assert 0.2 < times[1] < 0.5
    assert len(transient["inputs"]) >= 20

    cond = runaway["conductor_resistance"]
    assert abs(cond["critical_difference_analytic_vs_pde_pct"]) < 0.5
    assert abs(cond["pde_critical"]["critical_current_a"]
               - cond["lumped_pde_resistance"]["critical_current_a"]) < 2.0
    assert 0.4 < cond["ratio_90_c_to_critical"] < 0.55
    assert runaway["kirchhoff_check"]["max_temperature_error_k"] < 0.1
    assert runaway["kirchhoff_check"]["flux_relative_error"] < 0.002
    assert runaway["drying"]["hysteresis_modelled"] is False
    assert 5.0 < runaway["drying"]["rating_loss_percent"] < 8.0
    exact_dry = runaway["drying"]["exact_kirchhoff_buried"]
    assert abs(exact_dry["heat_rate_w_per_m"] - 54.04) < 0.05
    assert abs(exact_dry["rating_current_a"] - 991.6) < 0.2
    assert abs(runaway["drying"]["pde_minus_exact_rating_percent"]) < 0.1

    assert 18.0 < ground["fixed_summer_temperature_c"] < 25.0
    assert ground["base"]["hourly"]["non_conservative_hours"] == 8310
    assert abs(ground["base"]["hourly"]["headroom_percent_of_fixed"] - 13.246) < 0.05
    assert 6.0 < ground["base"]["hourly"]["mean_gain_current_percent"] < 6.6
    assert len(ground["fixed_assumptions"]) == 2
    assert 30.0 < ground["fixed_assumptions"][0]["non_conservative_percent"] < 45.0
    assert 15.0 < ground["fixed_assumptions"][1]["non_conservative_percent"] < 25.0
    assert len(ground["sensitivity"]) == 4
    assert ground["temperature_vs_resistivity"][
        "fixed_rating_ratio_rho_0_7_to_2_5"
    ] > ground["temperature_vs_resistivity"][
        "temperature_hourly_ratio_max_to_min"
    ]
    assert "not a rating method for real installations" in ground["disclaimer"]

    hyper = load_json("hyperbolic_results.json")
    assert abs(hyper["plucked_string"]["gibbs_limit_fraction"] - 0.089489872) < 1e-8
    assert abs(hyper["membrane"]["first_modes"][0]["exact_zero"] - 2.4048255577) < 1e-8
    beam = load_json("beams_green_results.json")
    assert abs(beam["beam"]["numeric_beta_l"][0] - 1.875104) < 1e-4
    assert abs(beam["plate"]["coefficient"] - 0.00406235) < 1e-6
    assert len(list((RESULTS / "convergence.json").read_text().splitlines())) > 20


def main() -> None:
    check_marked_tables()
    check_headline_numbers()
    print("Documented tables and headline numbers match results/.")


if __name__ == "__main__":
    main()
