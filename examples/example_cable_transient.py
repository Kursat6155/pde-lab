"""Transient loading of the illustrative buried cable."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import spsolve

from pdelab import cable, cable_transient as ct, elliptic

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def _line_source_grid(**overrides) -> dict:
    settings = dict(
        depth=0.8, box_width=30.0, box_depth=20.0, h_fine=0.004,
        half_window=0.06, source_radius=0.005, growth=1.12,
    )
    settings.update(overrides)
    return ct.build_line_source_grid(**settings)


def _line_source_steady(grid: dict, probes) -> float:
    bc = {side: ("dirichlet", 0.0)
          for side in ("top", "left", "right", "bottom")}
    system = elliptic.build_cartesian_system(
        grid["x_faces"], grid["y_faces"], grid["conductivity"], 0.0, bc
    )
    source = (grid["source_unit"] * grid["volume"]).ravel()
    field = spsolve(
        system.matrix, system.rhs(bc) + source
    ).reshape(len(grid["x"]), len(grid["y"]))
    values = cable.interpolate_points(
        X_coords=grid["x"], Y_coords=grid["y"], values=field,
        x_points=np.array([p[0] for p in probes]),
        y_points=np.array([p[1] for p in probes]),
    )
    return float(np.mean(values))


def _line_source_exact_field(x, y, depth):
    r = np.hypot(x, y + depth)
    r_image = np.hypot(x, y - depth)
    return np.log(np.maximum(r_image, 1e-300) / np.maximum(r, 1e-300)) / (
        2.0 * np.pi
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    data = ct.ILLUSTRATIVE_CABLE
    depth = float(data["depth_m"])
    k_soil = float(data["soil_conductivity_w_per_m_k"])
    alpha_soil = float(data["soil_diffusivity_m2_per_s"])
    probe_radius = 0.05
    probes = (
        (probe_radius, -depth),
        (0.0, -depth - probe_radius),
        (-probe_radius, -depth),
        (0.0, -depth + probe_radius),
    )

    # 1. Line source with image: improved grid and time-step error study.
    line_grid = _line_source_grid()
    checkpoints_hours = np.array([
        1.0, 24.0, 24.0 * 7.0, 24.0 * 30.0, 24.0 * 365.25,
        24.0 * 365.25 * 10.0,
    ])
    ratio = 1.12
    time_list = [1.0 / 3600.0]
    while time_list[-1] < checkpoints_hours[-1]:
        time_list.append(time_list[-1] * ratio)
    times_hours = np.unique(np.concatenate([time_list, checkpoints_hours]))
    line_run = ct.solve_line_source_step(
        line_grid, times_hours, probe_points=probes, theta=1.0,
    )
    line_values = line_run["probe_temperature_k_m_per_w"]
    exact_series = np.empty_like(line_values)
    for j, (px, py) in enumerate(probes):
        r = float(np.hypot(px, py + depth))
        r_image = float(np.hypot(px, py - depth))
        exact_series[:, j] = ct.line_source_with_image_temperature(
            r, r_image, times_hours * 3600.0,
            conductivity=k_soil, diffusivity=alpha_soil,
        )
    numeric_mean = np.mean(line_values, axis=1)
    exact_mean = np.mean(exact_series, axis=1)
    checkpoint_rows = []
    for target in checkpoints_hours:
        idx = int(np.argmin(np.abs(times_hours - target)))
        abs_error = float(np.max(np.abs(line_values[idx] - exact_series[idx])))
        checkpoint_rows.append({
            "time_hours": float(times_hours[idx]),
            "numeric_mean_k_m_per_w": float(numeric_mean[idx]),
            "exact_mean_k_m_per_w": float(exact_mean[idx]),
            "max_probe_abs_error_k_m_per_w": abs_error,
            "relative_error": float(abs_error / np.max(np.abs(exact_series[idx]))),
        })

    # Finer time stepping (ratio 1.06) estimates the time-step error.
    ratio_fine = 1.06
    time_list_fine = [1.0 / 3600.0]
    while time_list_fine[-1] < checkpoints_hours[-1]:
        time_list_fine.append(time_list_fine[-1] * ratio_fine)
    times_fine = np.unique(np.concatenate([time_list_fine, checkpoints_hours]))
    fine_run = ct.solve_line_source_step(
        line_grid, times_fine, probe_points=probes, theta=1.0,
    )
    fine_mean = np.mean(fine_run["probe_temperature_k_m_per_w"], axis=1)
    time_step_differences = []
    for target in checkpoints_hours:
        idx = int(np.argmin(np.abs(times_hours - target)))
        idx_fine = int(np.argmin(np.abs(times_fine - target)))
        time_step_differences.append(abs(float(
            numeric_mean[idx] - fine_mean[idx_fine]
        )))
    line_time_step_error = {
        "fine_ratio": ratio_fine,
        "max_abs_difference_k_m_per_w": float(max(time_step_differences)),
        "max_difference_by_checkpoint": [
            float(v) for v in time_step_differences
        ],
        "n_steps_main": int(len(times_hours)),
        "n_steps_fine": int(len(times_fine)),
    }

    # Single-factor cause study on the previous stretched grid.
    original_kwargs = dict(
        depth=depth, box_width=40.0, box_depth=30.0, h_fine=0.003,
        half_window=0.03, source_radius=0.005, growth=1.18,
    )
    original_grid = ct.build_line_source_grid(**original_kwargs)
    exact_probe_values = np.array([
        float(_line_source_exact_field(px, py, depth)) for px, py in probes
    ])
    exact_steady_mean = float(np.mean(exact_probe_values))
    original_steady = _line_source_steady(original_grid, probes)
    # Pure bilinear interpolation bias of the exact logarithmic field.
    original_exact_field = _line_source_exact_field(
        *np.meshgrid(original_grid["x"], original_grid["y"], indexing="ij"),
        depth,
    )
    interpolated_exact = cable.interpolate_points(
        X_coords=original_grid["x"], Y_coords=original_grid["y"],
        values=original_exact_field,
        x_points=np.array([p[0] for p in probes]),
        y_points=np.array([p[1] for p in probes]),
    )
    interpolation_bias = float(np.mean(interpolated_exact) - exact_steady_mean)
    variations = {}

    def add_variation(name: str, description: str, **overrides) -> None:
        grid = ct.build_line_source_grid(**{**original_kwargs, **overrides})
        value = _line_source_steady(grid, probes)
        variations[name] = {
            "description": description,
            "n_cells": int(len(grid["x"]) * len(grid["y"])),
            "steady_mean_k_m_per_w": value,
            "change_from_original_k_m_per_w": value - original_steady,
        }

    add_variation("finer_source_grid", "h_fine 0.003 -> 0.0015 m", h_fine=0.0015)
    add_variation("slower_stretching", "growth 1.18 -> 1.10", growth=1.10)
    add_variation("wider_fine_window", "half_window 0.03 -> 0.08 m",
                  half_window=0.08)
    add_variation("smaller_source_disc", "source_radius 0.005 -> 0.0025 m",
                  source_radius=0.0025)
    add_variation("larger_box", "box 40x30 -> 80x60 m",
                  box_width=80.0, box_depth=60.0)
    improved_steady = _line_source_steady(line_grid, probes)
    line_cause_study = {
        "exact_steady_probe_mean_k_m_per_w": exact_steady_mean,
        "original_grid_description": original_kwargs,
        "original_grid_steady_mean_k_m_per_w": original_steady,
        "original_excess_over_exact_k_m_per_w": original_steady - exact_steady_mean,
        "bilinear_interpolation_bias_k_m_per_w": interpolation_bias,
        "variations": variations,
        "improved_grid_description": {
            "box_width_m": 30.0, "box_depth_m": 20.0, "h_fine_m": 0.004,
            "half_window_m": 0.06, "growth": 1.12, "source_radius_m": 0.005,
        },
        "improved_grid_steady_mean_k_m_per_w": improved_steady,
        "improved_grid_excess_over_exact_k_m_per_w": (
            improved_steady - exact_steady_mean
        ),
        "finding": (
            "The original +0.0016 excess is dominated by the coarse stretched "
            "grid at and beyond the probe radius and in the far field, not by "
            "the source disc or box truncation; bilinear interpolation of the "
            "logarithm adds about +0.0002. Refining the fine grid alone leaves "
            "the stretched cells coarse, so it barely helps; reducing the "
            "stretch growth and widening the fine window removes most of it."
        ),
    }

    line_verification = {
        "n_cells": int(len(line_grid["x"]) * len(line_grid["y"])),
        "n_time_steps": int(len(times_hours)),
        "time_grid_ratio": ratio,
        "theta": 1.0,
        "probe_radius_m": probe_radius,
        "checkpoints": checkpoint_rows,
        "max_relative_error": max(row["relative_error"] for row in checkpoint_rows),
        "steady_line_source_approximation_k_m_per_w": (
            cable.line_source_thermal_resistance(
                1.0 / k_soil, depth, 2.0 * probe_radius
            )
        ),
        "time_step_study": line_time_step_error,
        "cause_study": line_cause_study,
    }

    # 2. Cable model: steady resistance and refined step response.
    grid = ct.build_cable_grid()
    steady = ct.solve_steady_cable(grid)
    s_pde = float(steady["thermal_resistance_k_m_per_w"])
    analytic = ct.analytic_total_resistance()
    external_pde = s_pde - analytic["total_internal_k_m_per_w"]
    steady_comparison = {
        "pde_total_k_m_per_w": s_pde,
        "analytic_total_k_m_per_w": analytic["total_k_m_per_w"],
        "total_relative_error_pct": float(
            100.0 * (s_pde - analytic["total_k_m_per_w"]) /
            analytic["total_k_m_per_w"]
        ),
        "analytic_internal_k_m_per_w": analytic["total_internal_k_m_per_w"],
        "analytic_external_bipolar_k_m_per_w": analytic["external_bipolar_k_m_per_w"],
        "pde_external_estimate_k_m_per_w": float(external_pde),
        "external_relative_error_pct": float(
            100.0 * (external_pde - analytic["external_bipolar_k_m_per_w"]) /
            analytic["external_bipolar_k_m_per_w"]
        ),
        "grid_cells": int(grid.n_cells),
    }

    n_hours = 720
    step = ct.step_response(grid, n_steps=n_hours, theta=1.0)
    step_values = step["response_k_m_per_w"]
    step_times = step["times_hours"]
    internal_times = step["internal_times_hours"]
    internal_values = step["internal_response_k_m_per_w"]

    # Time-step study: uniform coarse steps and a coarser adaptive schedule.
    dt_study = {}
    for dt_value in (1.0, 0.25, 0.0625):
        n_uniform = int(round(24.0 / dt_value))
        uniform_values = ct.solve_transient_cable(
            grid, np.ones(n_uniform), dt_hours=dt_value, theta=1.0,
        )["conductor_temperature_k"]
        max_rel = 0.0
        selected = {}
        for hour in (1, 2, 4, 8, 12, 24):
            value = float(uniform_values[int(round(hour / dt_value))])
            selected[str(hour)] = value
            max_rel = max(max_rel, abs(
                value - float(step_values[hour])
            ) / max(abs(float(step_values[hour])), 1e-12))
        for hour in range(1, 25):
            value = float(uniform_values[int(round(hour / dt_value))])
            max_rel = max(max_rel, abs(
                value - float(step_values[hour])
            ) / max(abs(float(step_values[hour])), 1e-12))
        dt_study[f"uniform_{dt_value:g}h"] = {
            "dt_hours": float(dt_value),
            "selected": selected,
            "max_relative_error_first_24h": float(max_rel),
        }
    step_coarse = ct.step_response(
        grid, n_steps=n_hours, theta=1.0, schedule_scale=0.5,
    )
    coarse_series_24 = np.interp(
        np.arange(1, 25), step_coarse["times_hours"],
        step_coarse["response_k_m_per_w"],
    )
    coarse_rel = float(np.max(np.abs(
        coarse_series_24 - step_values[1:25]
    ) / np.maximum(np.abs(step_values[1:25]), 1e-12)))
    dt_study["adaptive_coarse"] = {
        "schedule_scale": 0.5,
        "selected": {
            str(hour): float(step_coarse["response_k_m_per_w"][hour])
            for hour in (1, 2, 4, 8, 12, 24)
        },
        "max_relative_error_first_24h": coarse_rel,
    }
    dt_study["adaptive_production"] = {
        "schedule_scale": 1.0,
        "selected": {
            str(hour): float(step_values[hour])
            for hour in (1, 2, 4, 8, 12, 24)
        },
        "max_relative_error_first_24h": 0.0,
    }

    # 3. Daily load cycle by periodic convolution of the step response.
    load_factor = ct.DAILY_LOAD_FACTOR
    power_cycle = load_factor ** 2
    power_mean = float(np.mean(power_cycle))
    periodic = ct.periodic_daily_response(
        internal_times, internal_values, load_factor,
        steady_resistance_k_m_per_w=s_pde,
        sub_steps_per_hour=64, n_past_hours=n_hours,
    )
    peak_rise = float(periodic["peak_rise_k_m_per_w"])
    min_rise = float(np.min(periodic["total_rise_k_m_per_w"]))
    cyclic_factor = float(np.sqrt(s_pde / peak_rise))
    steady_temp_same_peak = float(
        float(data["reference_ground_temperature_c"])
        + (float(data["maximum_conductor_temperature_c"])
           - float(data["reference_ground_temperature_c"]))
        * (s_pde / peak_rise)
    )
    # Time-step error of the periodic peak from the coarser schedule.
    periodic_coarse = ct.periodic_daily_response(
        step_coarse["internal_times_hours"],
        step_coarse["internal_response_k_m_per_w"],
        load_factor, steady_resistance_k_m_per_w=s_pde,
        sub_steps_per_hour=64, n_past_hours=n_hours,
    )
    daily_peak_time_step_error = float(abs(
        periodic_coarse["peak_rise_k_m_per_w"] - peak_rise
    ))

    # Verify superposition against direct time stepping for a finite history.
    direct_powers = np.tile(power_cycle, 8)
    direct = ct.solve_transient_cable(
        grid, direct_powers, dt_hours=1.0, theta=1.0
    )["conductor_temperature_k"]
    uniform_step = ct.step_response(
        grid, n_steps=len(direct_powers), theta=1.0, refine_early=False,
    )["response_k_m_per_w"]
    convolution = ct.convolve_step_response(
        uniform_step[:len(direct_powers) + 1], direct_powers
    )
    superposition_difference = float(np.max(np.abs(convolution - direct)))

    daily_cycle = {
        "load_factor_profile": [float(v) for v in load_factor],
        "mean_load_factor": float(np.mean(load_factor)),
        "mean_squared_load_factor": power_mean,
        "dt_hours": 1.0 / 64.0,
        "sub_steps_per_hour": 64,
        "n_past_hours": n_hours,
        "theta": 1.0,
        "periodic_peak_rise_k_m_per_w": peak_rise,
        "periodic_min_rise_k_m_per_w": float(min_rise),
        "steady_rise_k_m_per_w": s_pde,
        "peak_to_steady_ratio": float(peak_rise / s_pde),
        "cyclic_rating_factor": cyclic_factor,
        "cyclic_peak_temperature_c": float(data["maximum_conductor_temperature_c"]),
        "steady_temperature_at_same_peak_current_c": steady_temp_same_peak,
        "steady_minus_cyclic_peak_k": float(
            steady_temp_same_peak - float(data["maximum_conductor_temperature_c"])
        ),
        "peak_end_of_hour_rise_k_m_per_w": float(
            periodic["peak_end_of_hour_rise_k_m_per_w"]
        ),
        "peak_end_of_hour_time_hours": float(
            periodic["peak_end_of_hour_time_hours"]
        ),
        "peak_inside_hours_rise_k_m_per_w": float(
            periodic["peak_inside_hours_rise_k_m_per_w"]
        ),
        "peak_inside_time_hours": float(
            periodic["peak_inside_time_hours"]
        ),
        "peak_phase_hour": float(periodic["peak_phase_hour"]),
        "peak_fraction_into_hour": float(periodic["peak_fraction_into_hour"]),
        "peak_time_step_error_k_m_per_w": daily_peak_time_step_error,
        "hourly_boundary_rise_k_m_per_w": [
            float(v) for v in periodic["hourly_boundary_rise_k_m_per_w"]
        ],
        "day_rise_k_m_per_w": [
            float(v) for v in periodic["total_rise_k_m_per_w"]
        ],
        "superposition_check": {
            "direct_steps": int(len(direct_powers)),
            "max_abs_difference_k_m_per_w": superposition_difference,
            "direct_last_day_peak": float(np.max(direct[-24:])),
            "convolution_last_day_peak": float(np.max(convolution[-24:])),
        },
    }

    # 4. Emergency overload from a 75 % preload using the same step response.
    preload = 0.75
    preload_temp = float(
        data["reference_ground_temperature_c"]
        + (data["maximum_conductor_temperature_c"]
           - data["reference_ground_temperature_c"]) * preload ** 2
    )
    limit = float(data["maximum_conductor_temperature_c"])
    t_ref = float(data["reference_ground_temperature_c"])
    rise_limit = limit - t_ref

    def overload_temperature(factor: float, times: np.ndarray,
                             response: np.ndarray) -> np.ndarray:
        return t_ref + rise_limit * (
            preload ** 2
            + (factor ** 2 - preload ** 2) * response / s_pde
        )

    def crossing_time(times: np.ndarray, temps: np.ndarray) -> float:
        idx = int(np.argmax(temps >= limit))
        if idx <= 0:
            return 0.0
        frac = (limit - temps[idx - 1]) / (temps[idx] - temps[idx - 1])
        return float(times[idx - 1] + frac * (times[idx] - times[idx - 1]))

    emergency = {
        "preload_fraction": preload,
        "preload_temperature_c": preload_temp,
        "limit_temperature_c": limit,
        "theta": 1.0,
        "time_step_error_source": "difference against schedule_scale = 0.5",
        "cases": [],
    }
    overload_curves = {}
    for factor in (1.2, 1.5):
        temps = overload_temperature(factor, internal_times, internal_values)
        time_limit = crossing_time(internal_times, temps)
        coarse_temps = overload_temperature(
            factor, step_coarse["internal_times_hours"],
            step_coarse["internal_response_k_m_per_w"],
        )
        coarse_time = crossing_time(
            step_coarse["internal_times_hours"], coarse_temps
        )
        overload_curves[factor] = (internal_times, temps)
        emergency["cases"].append({
            "overload_fraction": factor,
            "time_to_limit_hours": float(time_limit),
            "time_to_limit_coarse_hours": float(coarse_time),
            "time_step_error_hours": float(abs(time_limit - coarse_time)),
            "temperature_at_0_5h_c": float(np.interp(
                0.5, internal_times, temps
            )),
            "temperature_at_1h_c": float(np.interp(
                1.0, internal_times, temps
            )),
        })

    results = {
        "inputs": data,
        "line_source_verification": line_verification,
        "steady_comparison": steady_comparison,
        "step_response": {
            "dt_hours": 1.0,
            "theta": 1.0,
            "refined": True,
            "schedule": "1/128 h to 4 h, 1/32 h to 12 h, 1/8 h to 24 h, 1 h after",
            "times_hours": [float(v) for v in step_times],
            "response_k_m_per_w": [float(v) for v in step_values],
            "selected": [
                {"time_hours": hours,
                 "response_k_m_per_w": float(step_values[hours])}
                for hours in (1, 2, 4, 8, 12, 24, 48, 72, 120, 168, 240, 336)
            ],
            "time_step_study": dt_study,
            "max_relative_error_first_24h_adaptive_coarse": coarse_rel,
        },
        "daily_cycle": daily_cycle,
        "emergency_overload": emergency,
        "note": (
            "All cable data are an illustrative set, not a product; dielectric "
            "and screen/sheath losses are neglected; R = R20 is held constant "
            "in this linear loading section."
        ),
    }
    (RESULTS / "cable_transient_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    # Figure.
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ax = axes[0]
    ax.semilogx(times_hours, exact_mean, color="#0072B2", lw=1.4,
                label="exact line source + image")
    ax.semilogx(times_hours, numeric_mean, color="#D55E00", ls="--", lw=1.2,
                label="2D finite volume")
    ax.set_xlabel("Time (h)", fontsize=12)
    ax.set_ylabel("Temperature rise per W/m (K m/W)", fontsize=12)
    ax.set_title("Step load: line source with image", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    hours = np.arange(24)
    cycle_temp = (
        t_ref + rise_limit * periodic["hourly_boundary_rise_k_m_per_w"]
        / peak_rise
    )
    sub_hours = periodic["phase_times_hours"]
    sub_temp = (
        t_ref + rise_limit * periodic["total_rise_k_m_per_w"] / peak_rise
    )
    ax.plot(sub_hours, sub_temp, color="#56B4E9", lw=1.0, alpha=0.7,
            label="inside-hour resolution")
    ax.plot(hours, cycle_temp, "o-", color="#0072B2", lw=1.6, ms=3.5,
            label="hourly boundaries")
    ax.axhline(limit, color="#D55E00", ls="--", lw=1.1, label="90 °C limit")
    ax.axhline(steady_temp_same_peak, color="black", ls=":", lw=1.1,
               label=f"steady at peak: {steady_temp_same_peak:.1f} °C")
    ax.set_xlabel("Hour of day", fontsize=12)
    ax.set_ylabel("Conductor temperature (°C)", fontsize=12)
    ax.set_title(f"Daily cycle, cyclic factor {cyclic_factor:.3f}", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax = axes[2]
    for factor, color in ((1.2, "#0072B2"), (1.5, "#D55E00")):
        t_curve, temp = overload_curves[factor]
        mask = t_curve <= 6.0
        ax.plot(t_curve[mask], temp[mask], color=color, lw=1.6,
                label=f"{100 * factor:.0f} % after 75 % preload")
    ax.axhline(limit, color="black", ls="--", lw=1.0, label="90 °C limit")
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(50.0, 130.0)
    ax.set_xlabel("Time after step (h)", fontsize=12)
    ax.set_ylabel("Conductor temperature (°C)", fontsize=12)
    ax.set_title("Emergency overload from 75 % preload", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "cable_transient.png", bbox_inches="tight")
    plt.close(fig)

    print(
        f"Line-source max relative error {line_verification['max_relative_error']:.3e}; "
        f"time-step max diff "
        f"{line_time_step_error['max_abs_difference_k_m_per_w']:.3e}; "
        f"steady PDE {s_pde:.6f} vs analytic {analytic['total_k_m_per_w']:.6f}"
    )
    print(
        f"Cyclic factor {cyclic_factor:.4f}, peak hour {periodic['peak_phase_hour']:.3f} "
        f"(boundary {periodic['peak_end_of_hour_rise_k_m_per_w']:.6f}, "
        f"inside {periodic['peak_inside_hours_rise_k_m_per_w']:.6f}); "
        f"steady at same peak {steady_temp_same_peak:.2f} °C; "
        f"superposition diff {superposition_difference:.2e}; "
        f"daily time-step error {daily_peak_time_step_error:.2e}"
    )
    for case in emergency["cases"]:
        print(
            f"Overload {case['overload_fraction']:.1f}: "
            f"{case['time_to_limit_hours']:.3f} h to 90 °C "
            f"(time-step error {case['time_step_error_hours']:.4f} h)"
        )


if __name__ == "__main__":
    main()
