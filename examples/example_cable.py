"""Buried cable thermal resistance and the sand box experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

from pdelab import cable, data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

AMBIENTS = (40.0, 3.9)
SUMMARY_KEYS = (
    "ambient_c", "n", "mae", "bias", "max_abs", "rmse",
    "published_mae", "published_bias", "published_max_abs",
    "model_minus_published_mae",
)


def _summary(metrics: dict) -> dict:
    return {key: metrics[key] for key in SUMMARY_KEYS}


def _solve_case(
    grid: cable.SandboxGrid,
    rows: list[dict],
    ambient_c: float,
    *,
    boundary: str,
    k_sand: float = 0.3,
    wall_h: float | None = None,
    power_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    temperature = cable.solve_sandbox_temperature(
        grid, ambient_c=ambient_c, boundary=boundary, k_sand=k_sand,
        wall_h=wall_h, power_scale=power_scale,
    )
    predicted = cable.predict_sandbox_rows(grid, temperature, rows, ambient_c)
    metrics = cable.case_metrics(grid, rows, ambient_c, predicted=predicted)
    return temperature, metrics


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)

    rows = data.load_sandbox_measurements()
    grid_settings = {"h_fine": 0.003, "h_coarse": 0.03}
    grid = cable.build_sandbox_grid(**grid_settings)
    hand_balance = cable.hand_energy_balance()

    cases: dict[str, dict] = {"insulated": {}, "sides_ambient": {}}
    fields_40: dict[str, np.ndarray] = {}
    for ambient in AMBIENTS:
        for name, boundary, key in (
            ("insulated", "insulated", "insulated"),
            ("sides_ambient", "sides_ambient", "sides_ambient"),
        ):
            temperature, metrics = _solve_case(
                grid, rows, ambient, boundary=boundary
            )
            cases[key][f"{ambient:g}"] = metrics
            if ambient == 40.0:
                fields_40[key] = temperature

    # Residual grid uncertainty: sensor temperatures on a finer grid.
    fine_grid = cable.build_sandbox_grid(h_fine=0.0015, h_coarse=0.015)
    grid_uncertainty = {
        "h_fine_m": grid_settings["h_fine"],
        "h_coarse_m": grid_settings["h_coarse"],
        "finer_h_fine_m": 0.0015,
        "finer_h_coarse_m": 0.015,
        "finer_cells": fine_grid.n_cells,
        "note": "linear model: the same sensor-temperature difference applies at both ambients",
        "by_boundary": {},
    }
    for key, fine_key in (("insulated", "insulated"),
                          ("sides_ambient", "sides_ambient")):
        temps = fine_grid, cable.solve_sandbox_temperature(
            fine_grid, ambient_c=40.0, boundary=fine_key
        )
        pred_coarse = cable.predict_sandbox_rows(
            grid, fields_40[key], rows, 40.0
        )
        pred_fine = cable.predict_sandbox_rows(
            fine_grid, temps[1], rows, 40.0
        )
        diff = pred_fine - pred_coarse
        grid_uncertainty["by_boundary"][key] = {
            "max_abs_k": float(np.max(np.abs(diff))),
            "rms_k": float(np.sqrt(np.mean(diff ** 2))),
        }

    wall_fit = cable.fit_wall_heat_transfer(grid, rows, ambient_c=40.0)
    fitted_wall: dict[str, dict] = {}
    for ambient in AMBIENTS:
        _, metrics = _solve_case(
            grid, rows, ambient, boundary="sides_robin",
            wall_h=wall_fit["wall_h_w_per_m2_k"],
        )
        fitted_wall[f"{ambient:g}"] = metrics

    k_fit = cable.fit_sand_conductivity(grid, rows, ambient_c=40.0)
    fitted_k: dict[str, dict] = {}
    for ambient in AMBIENTS:
        _, metrics = _solve_case(
            grid, rows, ambient, boundary="sides_ambient",
            k_sand=k_fit["sand_k_w_per_m_k"],
        )
        fitted_k[f"{ambient:g}"] = metrics

    ambient_differences = cable.measured_ambient_differences(rows)

    # Sensitivities for the uncertain geometry and linear power.
    sensitivities: dict[str, dict] = {}
    implied_fill_depth = cable.SANDBOX_INPUTS["implied_fill_depth_m"]
    variants = [
        ("width_1_56_m", "box width 1.56 m from the published figure", None),
        ("fill_depth_0_83_m",
         "fill height 0.83 m below surface implied by 1.38 m3 / "
         "(1.56 m x 1.06 m); bottom insulated, material below unknown",
         None),
        ("power_25_w_per_m", "20 W over 0.80 m heater length", 25.0 / 20.0),
        ("power_34_60_w_per_m", "20 W over 0.578 m winding", (20.0 / 0.578) / 20.0),
    ]
    for name, description, power_scale in variants:
        if name == "width_1_56_m":
            variant_grid = cable.build_sandbox_grid(**grid_settings, width=1.56)
            scale = 1.0
        elif name == "fill_depth_0_83_m":
            variant_grid = cable.build_sandbox_grid(
                **grid_settings, width=1.56,
                bottom=cable.SANDBOX_INPUTS["surface_y_m"] - implied_fill_depth,
            )
            scale = 1.0
        else:
            variant_grid = grid
            scale = float(power_scale)
        variant_cases = {}
        for ambient in AMBIENTS:
            _, metrics = _solve_case(
                variant_grid, rows, ambient, boundary="sides_ambient",
                power_scale=scale,
            )
            variant_cases[f"{ambient:g}"] = _summary(metrics)
        sensitivities[name] = {
            "description": description,
            "n_cells": variant_grid.n_cells,
            "cases": variant_cases,
        }

    # One buried cable: exact bipolar, line-source approximation and grid solve.
    resistivity = 1.0
    depth = 0.8
    diameter = 0.1
    reference_cable = cable.solve_buried_cable(
        resistivity=resistivity, depth=depth, diameter=diameter,
        box_width=128.0 * depth, box_depth=64.0 * depth,
        h_fine=0.0025, growth=1.10,
    )
    exact_r = reference_cable["exact"]
    approx_r = reference_cable["approximation"]
    numeric_r = reference_cable["resistance"]

    coarse_h = 0.01
    truncation_reference = cable.solve_buried_cable(
        resistivity=resistivity, depth=depth, diameter=diameter,
        box_width=128.0 * depth, box_depth=64.0 * depth,
        h_fine=coarse_h, growth=1.10,
    )["resistance"]
    width_study = []
    for factor in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        result = cable.solve_buried_cable(
            resistivity=resistivity, depth=depth, diameter=diameter,
            box_width=factor * depth, box_depth=32.0 * depth,
            h_fine=coarse_h, growth=1.10,
        )
        width_study.append(
            {
                "width_factor_l": factor,
                "width_m": result["box_width"],
                "box_depth_m": result["box_depth"],
                "resistance": result["resistance"],
                "error_vs_large_box": result["resistance"] - truncation_reference,
            }
        )
    depth_study = []
    for factor in (1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0):
        result = cable.solve_buried_cable(
            resistivity=resistivity, depth=depth, diameter=diameter,
            box_width=64.0 * depth, box_depth=factor * depth,
            h_fine=coarse_h, growth=1.10,
        )
        depth_study.append(
            {
                "depth_factor_l": factor,
                "box_width_m": result["box_width"],
                "box_depth_m": result["box_depth"],
                "resistance": result["resistance"],
                "error_vs_large_box": result["resistance"] - truncation_reference,
            }
        )

    # Grid convergence of the resistance at a fixed large box.
    grid_convergence = []
    for h_value in (0.04, 0.02, 0.01, 0.005):
        result = cable.solve_buried_cable(
            resistivity=resistivity, depth=depth, diameter=diameter,
            box_width=64.0 * depth, box_depth=40.0 * depth,
            h_fine=h_value, growth=1.10,
        )
        grid_convergence.append(
            {
                "h_fine_m": h_value,
                "resistance": result["resistance"],
                "error_vs_approx": result["resistance"] - approx_r,
            }
        )

    # Isothermal cable-surface check: high-conductivity cable disk.
    isothermal_cases = {}
    for label, depth_case, diameter_case in (
        ("deep_u16", 0.8, 0.1),
        ("shallow_u3", 0.15, 0.1),
    ):
        points = []
        for h_case in (0.01, 0.005, 0.0025, 0.00125):
            high = cable.solve_buried_cable(
                resistivity=1.0, depth=depth_case, diameter=diameter_case,
                box_width=64.0 * depth_case, box_depth=32.0 * depth_case,
                h_fine=h_case, cable_conductivity=1.0e6,
            )
            uniform = cable.solve_buried_cable(
                resistivity=1.0, depth=depth_case, diameter=diameter_case,
                box_width=64.0 * depth_case, box_depth=32.0 * depth_case,
                h_fine=h_case,
            )
            points.append({
                "h_fine_m": h_case,
                "high_conductivity_resistance": high["resistance"],
                "high_conductivity_minus_exact": high["resistance"] - high["exact"],
                "uniform_source_resistance": uniform["resistance"],
                "uniform_source_minus_approximation": (
                    uniform["resistance"] - uniform["approximation"]
                ),
            })
        isothermal_cases[label] = {
            "depth_m": depth_case,
            "diameter_m": diameter_case,
            "u": 2.0 * depth_case / diameter_case,
            "exact": high["exact"],
            "approximation": high["approximation"],
            "cable_conductivity_w_per_m_k": 1.0e6,
            "points": points,
        }

    results = {
        "inputs": {
            "sandbox": cable.SANDBOX_INPUTS,
            "grid_h_fine_m": grid_settings["h_fine"],
            "grid_h_coarse_m": grid_settings["h_coarse"],
            "grid_cells": grid.n_cells,
            "cable_example": {
                "soil_resistivity_k_m_per_w": resistivity,
                "depth_m": depth,
                "diameter_m": diameter,
                "note": "illustrative cable and soil values, not a specific installation",
            },
        },
        "data_summary": {
            "total_rows": len(rows),
            "use_rows": sum(1 for row in rows if row["use"]),
            "unused_rows": sum(1 for row in rows if not row["use"]),
            "ambient_40_rows": sum(
                1 for row in rows if row["use"] and row["ambient_c"] == 40.0
            ),
            "ambient_3_9_rows": sum(
                1 for row in rows if row["use"] and row["ambient_c"] == 3.9
            ),
        },
        "hand_energy_balance": hand_balance,
        "cases": cases,
        "fit_wall": {
            "parameters": wall_fit,
            "cases": {key: _summary(val) for key, val in fitted_wall.items()},
        },
        "fit_sand_k": {
            "parameters": k_fit,
            "cases": {key: _summary(val) for key, val in fitted_k.items()},
        },
        "ambient_differences": ambient_differences,
        "grid_uncertainty": grid_uncertainty,
        "isothermal_check": isothermal_cases,
        "sensitivities": sensitivities,
        "cable": {
            "exact": exact_r,
            "approximation": approx_r,
            "numerical": numeric_r,
            "exact_minus_approximation": exact_r - approx_r,
            "numerical_minus_exact": numeric_r - exact_r,
            "numerical_minus_approximation": numeric_r - approx_r,
            "relative_error_vs_exact_pct": 100.0 * (numeric_r - exact_r) / exact_r,
            "numerical_box_width_m": reference_cable["box_width"],
            "numerical_box_depth_m": reference_cable["box_depth"],
            "numerical_h_fine_m": reference_cable["h_fine"],
            "numerical_cells": reference_cable["n_cells"],
            "truncation_h_fine_m": coarse_h,
            "truncation_reference_resistance": truncation_reference,
            "width_study": width_study,
            "depth_study": depth_study,
            "grid_convergence": grid_convergence,
        },
    }
    (RESULTS / "cable_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    # Predictions table for every row in the raw data file.
    prediction_rows = []
    for row in rows:
        prediction_rows.append(
            {
                "sensor": row["sensor"],
                "x_mm": row["x_mm"],
                "y_mm": row["y_mm"],
                "ambient_c": row["ambient_c"],
                "measured_c": row["measured_c"],
                "published_model_c": row["published_model_c"],
                "use": "yes" if row["use"] else "no",
                "note": row["note"],
            }
        )
    # build per-row interpolation with matching ambient; easier loop by ambient
    by_ambient = {}
    for ambient in AMBIENTS:
        xs = np.array([
            row["x_mm"] / 1000.0 for row in rows if row["ambient_c"] == ambient
        ])
        ys = np.array([
            row["y_mm"] / 1000.0 for row in rows if row["ambient_c"] == ambient
        ])
        by_ambient[ambient] = []
        for name, boundary, kwargs in (
            ("model_insulated_c", "insulated", {}),
            ("model_sides_ambient_c", "sides_ambient", {}),
            ("model_wall_fit_c", "sides_robin",
             {"wall_h": wall_fit["wall_h_w_per_m2_k"]}),
            ("model_k_fit_c", "sides_ambient",
             {"k_sand": k_fit["sand_k_w_per_m_k"]}),
        ):
            temperature = cable.solve_sandbox_temperature(
                grid, ambient_c=ambient, boundary=boundary, **kwargs
            )
            by_ambient[ambient].append(
                cable.interpolate_points(
                    X_coords=grid.x, Y_coords=grid.y, values=temperature,
                    x_points=xs, y_points=ys,
                )
            )
    indices = {ambient: 0 for ambient in AMBIENTS}
    for out in prediction_rows:
        ambient = out["ambient_c"]
        idx = indices[ambient]
        vals = [field[idx] for field in by_ambient[ambient]]
        indices[ambient] += 1
        out["model_insulated_c"] = float(vals[0])
        out["model_sides_ambient_c"] = float(vals[1])
        out["model_wall_fit_c"] = float(vals[2])
        out["model_k_fit_c"] = float(vals[3])
    with (RESULTS / "sandbox_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_rows)

    # Key sandbox figure: finer grid, shared round colour scale and sensors
    # coloured by the measured 40 °C values.
    figure_grid = cable.build_sandbox_grid(h_fine=0.0015, h_coarse=0.015)
    fields_figure = {}
    for key, boundary in (("insulated", "insulated"),
                          ("sides_ambient", "sides_ambient")):
        fields_figure[key] = cable.solve_sandbox_temperature(
            figure_grid, ambient_c=40.0, boundary=boundary
        )
    used_rows = [row for row in rows if row["use"]]
    used_40 = [
        row for row in used_rows if abs(row["ambient_c"] - 40.0) < 1e-6
    ]
    sensor_x_40 = np.array([row["x_mm"] / 1000.0 for row in used_40])
    sensor_y_40 = np.array([row["y_mm"] / 1000.0 for row in used_40])
    sensor_t_40 = np.array([row["measured_c"] for row in used_40])
    other_xy = sorted({
        (row["x_mm"] / 1000.0, row["y_mm"] / 1000.0)
        for row in used_rows
        if abs(row["ambient_c"] - 40.0) > 1e-6
    } - set(zip(sensor_x_40, sensor_y_40)))
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8))
    levels = np.arange(40.0, 171.0, 5.0)
    norm = matplotlib.colors.Normalize(vmin=40.0, vmax=170.0)
    for ax, key, title in (
        (axes[0], "insulated",
         "Case 1: sides and bottom insulated (40 °C ambient)"),
        (axes[1], "sides_ambient",
         "Case 2: sides held at ambient (40 °C)"),
    ):
        T = fields_figure[key]
        cmap = ax.contourf(
            figure_grid.x, figure_grid.y, T.T,
            levels=levels, cmap="inferno", norm=norm,
        )
        ax.scatter(
            sensor_x_40, sensor_y_40, c=sensor_t_40, cmap="inferno",
            norm=norm, s=58, edgecolors="white", linewidths=1.1,
            zorder=6,
        )
        if other_xy:
            ax.scatter(
                [p[0] for p in other_xy], [p[1] for p in other_xy],
                facecolors="none", edgecolors="white", s=44,
                linewidths=1.2, zorder=5,
            )
        heater_x_vals = cable.SANDBOX_INPUTS["heater_x_m"]
        ax.scatter(
            heater_x_vals,
            [cable.SANDBOX_INPUTS["heater_y_m"]] * len(heater_x_vals),
            marker="o", facecolors="none", edgecolors="cyan", s=80,
            linewidths=1.4, zorder=7,
        )
        ax.set_xlim(0.0, 1.53)
        ax.set_ylim(0.0, 1.50)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=12)
        ax.set_ylabel("y (m)", fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.tick_params(labelsize=11)
        cbar = fig.colorbar(
            cmap, ax=ax, fraction=0.046, pad=0.04, ticks=np.arange(40, 171, 20)
        )
        cbar.set_label("Temperature (°C)", fontsize=11)
        cbar.ax.tick_params(labelsize=10)
    from matplotlib.lines import Line2D
    map_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D55E00",
               markeredgecolor="white", markersize=8,
               label="sensor used at 40 °C (fill: measured temperature, same scale)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor="0.45", markersize=8,
               label="sensor used only at 3.9 °C"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor="cyan", markersize=9, label="heater"),
    ]
    fig.legend(handles=map_handles, loc="lower center", ncol=3,
               frameon=False, fontsize=10, bbox_to_anchor=(0.36, -0.01))
    ax = axes[2]
    style = {
        ("insulated", 40.0): ("#D55E00", "^", "case 1, 40 °C"),
        ("insulated", 3.9): ("#E69F00", "v", "case 1, 3.9 °C"),
        ("sides_ambient", 40.0): ("#0072B2", "o", "case 2, 40 °C"),
        ("sides_ambient", 3.9): ("#56B4E9", "s", "case 2, 3.9 °C"),
    }
    low, high = 0.0, 185.0
    for key, ambient in style:
        metrics = cases[key][f"{ambient:g}"]
        color, marker, label = style[(key, ambient)]
        ax.scatter(
            metrics["measured_c"], metrics["model_c"], color=color,
            marker=marker, s=40, alpha=0.85,
            label=f"{label} (MAE {metrics['mae']:.2f} K)",
        )
    ax.plot([low, high], [low, high], color="black", ls="--", lw=1.0,
            label="1:1")
    ax.set_xlim(low, 100.0)
    ax.set_ylim(low, high)
    ax.set_xlabel("Measured temperature (°C)", fontsize=12)
    ax.set_ylabel("Model temperature (°C)", fontsize=12)
    ax.set_title("Measured against modelled temperatures", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])
    fig.savefig(DOCS / "img" / "sandbox_temperature.png", bbox_inches="tight")
    plt.close(fig)

    # Buried cable field figure.
    field = cable.solve_buried_cable(
        resistivity=resistivity, depth=depth, diameter=diameter,
        box_width=8.0 * depth, box_depth=5.0 * depth,
        h_fine=0.005, growth=1.08,
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    xf = field["x_faces"]
    yf = field["y_faces"]
    T = field["temperature"]
    mesh = ax.pcolormesh(xf, yf, T.T, cmap="magma", shading="auto")
    ax.contour(
        0.5 * (xf[:-1] + xf[1:]), 0.5 * (yf[:-1] + yf[1:]),
        T.T, levels=12, colors="white", linewidths=0.45, alpha=0.7,
    )
    circle = plt.Circle((0.0, -depth), diameter / 2.0, fill=False,
                        edgecolor="cyan", lw=1.2)
    ax.add_patch(circle)
    ax.axhline(0.0, color="black", lw=1.2)
    ax.set_xlim(-4.0 * depth, 4.0 * depth)
    ax.set_ylim(-4.0 * depth, 0.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        "Buried cable temperature field (rho = 1.0 K m/W, L = 0.8 m, D = 0.1 m)"
    )
    fig.colorbar(mesh, ax=ax, label="Temperature rise per linear power (K m/W)")
    fig.tight_layout()
    fig.savefig(DOCS / "img" / "cable_field.png", bbox_inches="tight")
    plt.close(fig)

    print(
        "Case 1 insulated: "
        f"MAE {cases['insulated']['40']['mae']:.2f} K (40 °C), "
        f"{cases['insulated']['3.9']['mae']:.2f} K (3.9 °C); "
        "case 2 sides held: "
        f"MAE {cases['sides_ambient']['40']['mae']:.2f} K (40 °C), "
        f"{cases['sides_ambient']['3.9']['mae']:.2f} K (3.9 °C)"
    )
    print(
        f"Fit wall h = {wall_fit['wall_h_w_per_m2_k']:.0f} W/(m2 K) "
        f"(at upper bound: {wall_fit['at_upper_bound']}); "
        f"fit sand k = {k_fit['sand_k_w_per_m_k']:.4f} W/(m K)"
    )
    print(
        f"Cable resistance: exact {exact_r:.6f}, approx {approx_r:.6f}, "
        f"numerical {numeric_r:.6f} K m/W"
    )


if __name__ == "__main__":
    main()
