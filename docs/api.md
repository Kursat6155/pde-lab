# API reference

The package is `pdelab`. Numerical modules contain pure functions without
plotting or file access. Measurements are loaded only by `pdelab.data`, and
figures are made by scripts in `examples/`.

## Quick start

The installed package includes the raw measurements, so this works from any
directory after `pip install git+https://github.com/Kursat6155/pde-lab`:

```python
from pdelab import beams, cable, data, hyperbolic

print(round(cable.bipolar_thermal_resistance(1.0, 0.8, 0.1), 6))
print(round(cable.line_source_thermal_resistance(1.0, 0.8, 0.1), 6))
print(round(float(hyperbolic.bessel_zeros(0, 1)[0]), 6))
print(round(beams.simply_supported_square_plate_deflection(60)["coefficient"], 8))

rows = data.load_sandbox_measurements()
print(len(rows), sum(row["use"] for row in rows))
potsdam = data.load_potsdam_soil_temperature()
print(len(potsdam["time"]), potsdam["missing"][0])
```

The printed values are approximately `0.551433`, `0.551589`, `2.404826`,
`0.00406222`, `34 30` and `122727 11`. The `laplace` checks and a small
solve are shown below.

## `pdelab.elliptic`

- `solve_poisson(x_faces, y_faces, k, source, bc)` - cell-centred
  finite-volume solve of `-div(k grad T) = source` on a non-uniform tensor
  grid. `k` and `source` can be scalars, arrays of shape `(nx, ny)` or
  callables; `bc` maps `left`, `right`, `bottom`, `top` to
  `("dirichlet", value)`, `("neumann", outward_flux)` or
  `("robin", (h, ambient))`. Values may be arrays along a side.
- `solve_laplace(x_faces, y_faces, k, bc)` - zero-source convenience wrapper.
- `build_cartesian_system(x_faces, y_faces, k, source=0.0, bc=None)` - return
  a `System` with sparse `matrix`, `volume`, `boundary_terms` and `rhs(bc)`;
  used for time stepping with changing boundary values.
- `build_cartesian_system_1d(x_faces, k, source=0.0, bc=None)` and
  `solve_poisson_1d(...)` - the one-dimensional version.
- `radial_faces(r_inner, r_outer, n_cells, growth=1.0)` - radial faces,
  optionally geometrically stretched.
- `build_radial_system(r_faces, k, source=0.0, bc=None, geometry="cylinder")`
  and `solve_radial(r_faces, k, source, bc, geometry="cylinder")` - 1D
  radial cylinder or sphere with exact logarithmic or spherical face
  resistances; radial sides are named `inner` and `outer`.
- `manufactured_solution(x, y)` - returns `(T, k, source)` for the
  exponential manufactured test on the unit square.
- `laplace_rectangle_fourier(x, y, width=1.0, height=1.0, top_value=1.0,
  n_terms=199)` - constant-top Fourier sine series.
- `laplace_rectangle_sine(x, y, width=1.0, height=1.0)` - single sine mode
  exact solution.
- `poisson_disc(r, radius=1.0, source=1.0, k=1.0)` - radial disc solution.
- `poisson_integral_disc(boundary_fn, r, theta, radius=1.0, n_quad=512)` -
  Poisson integral formula for a harmonic function in a disc.

## `pdelab.parabolic`

- `solve_heat_1d(x_faces, *, k, initial, dt, n_steps, theta=0.5,
  capacity=1.0, bc=None, source=0.0, store_every=1)` - theta scheme in 1D
  returning a `HeatTrace` with `times`, `temperature` and `x`.
- `solve_heat_2d(x_faces, y_faces, *, k, initial, dt, n_steps, theta=0.5,
  capacity=1.0, bc=None, source=0.0, store_every=1)` - the same on a tensor
  grid. `bc` values may be callables of time.
- `solve_heat_radial(r_faces, *, k, initial, dt, n_steps, theta=0.5,
  capacity=1.0, bc=None, source=0.0, geometry="cylinder", store_every=1)` -
  radial heat equation.
- `mode_decay_1d(x, t, k=1.0, capacity=1.0, length=1.0)` and
  `mode_decay_2d(x, y, t, k=1.0, capacity=1.0, length=1.0)` - separated mode
  exact solutions.
- `erfc_similarity(x, t, alpha=1.0, surface_temperature=1.0)` - half-space
  similarity solution.
- `periodic_surface_temperature(x, t, omega=1.0, alpha=1.0,
  amplitude=1.0)` - damped thermal wave.
- `explicit_stability_limit(dx, alpha, dim=1)` and `cn_ringing_example(...)`.

## `pdelab.hyperbolic`

- `leapfrog_1d(x, *, c, initial, velocity=0.0, dt, n_steps, bc_left=0.0,
  bc_right=0.0, store_every=1)` - second-order leapfrog wave solver on a
  uniform nodal grid; raises `ValueError` above Courant number one.
- `d_alembert(x, t, *, c, initial, velocity=None)` and
  `d_alembert_displacement(x, t, c, initial)` - exact solution on the line.
- `cfl_number(c, dt, dx)`, `numerical_dispersion(k, *, c, dx, dt)`,
  `characteristic_lines(x_starts, c, t_max, n_points=101)`,
  `reflected_characteristic_path(x0, direction, c, t_max, *, length=1.0,
  n_points=401)` and `domain_of_dependence(x, t, c)`.
- `plucked_string_initial`, `plucked_string_coefficients`,
  `plucked_string_fourier` and `plucked_string_slope_fourier` - triangular
  pluck and its sine series.
- `gibbs_limit_fraction()`, `gibbs_partial_sum_fraction(n_terms)` and
  `plucked_slope_gibbs_fraction(...)`.
- `bessel_zeros(m, n=3)`, `membrane_frequencies(c, radius, n_radial=1,
  m_values=(0, 1, 2))` and `radial_eigenvalues(n_cells, *, radius=1.0, m=0,
  n_modes=3)`.

## `pdelab.beams` and `pdelab.green`

- `clamped_free_beam_beta_lengths(n_cells=160, *, length=1.0, n_modes=3)`
  and `clamped_free_beam_frequencies(...)`.
- `beam_mode_shape(n_cells=160, mode=1)`.
- `simply_supported_square_plate_deflection(n_cells=60, *, side=1.0,
  load=1.0, rigidity=1.0)` - two successive Poisson solves.
- `half_plane_green(x, y, *, x0, y0, conductivity=1.0,
  boundary="dirichlet")` - point source with an image.
- `point_source_3d(...)`, `line_source_temperature(r, t, *,
  power_per_length=1.0, conductivity=1.0, diffusivity=1.0)` - the
  exponential integral `exp1` wrapper is `exponential_integral(x)`.

## `pdelab.cable` and `pdelab.data`

- `bipolar_thermal_resistance(resistivity, depth, diameter)` - exact
  isothermal buried-cable resistance.
- `line_source_thermal_resistance(resistivity, depth, diameter)` - the
  `ln(2u)` approximation.
- `circle_area_fractions(x_faces, y_faces, cx, cy, radius, n_sub=8)` -
  sub-cell area fractions in Cartesian cut cells.
- `solve_buried_cable(*, resistivity=1.0, depth=0.8, diameter=0.1,
  box_width=None, box_depth=None, h_fine=0.0025, growth=1.10,
  n_angles=128, cable_conductivity=None, n_sub=8)` - finite-volume cable
  field and mean-circle resistance; with `cable_conductivity` given, the
  cable disk is a high-conductivity isothermal limit.
- `SANDBOX_INPUTS`, `SandboxGrid`, `build_sandbox_grid(...)` (area-fraction
  cut cells), `sandbox_conductivity(grid, k_sand=0.3)`,
  `solve_sandbox_temperature(grid, *, ambient_c, boundary="sides_ambient",
  k_sand=0.3, surface_film=10.0, wall_h=None, power_scale=1.0)`. Boundary
  modes are `"insulated"`, `"sides_ambient"` and `"sides_robin"`.
- `predict_sandbox_rows`, `case_metrics`, `hand_energy_balance`,
  `fit_wall_heat_transfer`, `fit_sand_conductivity` and
  `measured_ambient_differences`.
- `interpolate_points(*, X_coords, Y_coords, values, x_points, y_points)` -
  bilinear interpolation helper.
- `load_sandbox_measurements()` and `ambient_rows(rows, ambient_c)` - read
  the packaged sand box CSV and filter used rows.
- `load_potsdam_soil_temperature()` - read the packaged gzip CSV of DWD
  hourly soil temperatures and return arrays including `time`, `year`,
  `month`, `day_of_year`, the five depth columns and `missing`.

## `pdelab.soil`

- `regularise_potsdam(data)` - insert missing hours, keep target depths as
  `nan`, and linearly interpolate the 5 cm driver over its short gaps.
- `soil_grid(*, top_depth=0.05, bottom_depth=10.0, dx_fine=0.01,
  fine_zone=1.5, growth=1.16)` - stretched 1D grid below 5 cm.
- `simulate_soil_temperature(surface_c, alpha, *, dt_hours=1.0,
  bottom_depth=10.0, dx_fine=0.01, fine_zone=1.5, initial_c=None,
  eval_depths=(0.20, 0.50, 1.00), grid_faces=None)` - Crank-Nicolson solve
  driven only by the 5 cm surface series.
- `exponential_running_mean(series, tau_hours)` and
  `fit_exponential_running_mean_baseline(surface_c, target_c, train_mask,
  ...)` - causal exponential running-mean baseline with a fitted time
  constant and linear map per depth.
- `fit_soil_diffusivity(surface_c, measured_depth_c, fit_mask, *,
  depth=1.0, ...)` - bounded continuous fit of diffusivity to the MAE at
  100 cm.
- `day_of_year_baseline(data, depth_key, train_year, n_days=366)`,
  `annual_harmonic_fit(time_days, values)`,
  `predict_annual_harmonic(time_days, fit)` and
  `annual_wave_diffusivity(data, ...)` - baselines and the two independent
  annual-wave estimates.
- `metrics_against_measured(model_c, measured_c)` and `subset_time(data,
  mask)`.

## `pdelab.cable_transient`

- `ILLUSTRATIVE_CABLE` and `DAILY_LOAD_FACTOR` - all illustrative cable
  assumptions and the 24-hour load shape.
- `build_cable_grid(*, depth=None, diameter=None, box_width=40.0,
  box_depth=24.0, h_fine=0.0015, half_window=0.045, growth=1.14,
  n_sub=8)` - `CableGrid` with layer area fractions, harmonic cell
  conductivity and volumetric heat capacity.
- `solve_steady_cable(grid, *, power_per_length=1.0)`,
  `analytic_internal_resistance()` and `analytic_total_resistance()`.
- `solve_transient_cable(grid, power_history, *, dt_hours=1.0, theta=0.5,
  initial_temperature_k=0.0, observe="conductor")` - 2D theta stepping with
  piecewise-constant linear power.
- `step_response(grid, *, dt_hours=1.0, n_steps=240, theta=0.5,
  refine_early=True, schedule_scale=1.0)` - unit step response with small
  early implicit-Euler steps by default; returns hourly and internal arrays.
- `convolve_step_response(step_values, load_values)` and
  `periodic_daily_response(step_times_hours, step_values_k_m_per_w,
  load_factor, *, steady_resistance_k_m_per_w, sub_steps_per_hour=64,
  n_past_hours=720)` - linear superposition and periodic daily convolution
  including inside-hour samples.
- `line_source_with_image_temperature(r, r_image, t, *,
  power_per_length=1.0, conductivity=1.0, diffusivity=5.0e-7)` - exact E1
  solution with image.
- `build_line_source_grid(...)` and `solve_line_source_step(grid, times_hours,
  *, probe_points, theta=0.5)` - 2D verification problem.
- `conductor_resistance_ohm_per_m(temperature_c)` and
  `moist_rating_current(total_resistance_k_m_per_w, *,
  max_temperature_c=90.0)` are also used from `runaway`.

## `pdelab.runaway`

- `conductor_resistance_ohm_per_m(temperature_c)`,
  `lumped_critical_current(total_resistance_k_m_per_w)`,
  `solve_steady_resistance_pde(grid, current_a, ...)` and
  `critical_current_pde(grid, ...)` - temperature-dependent resistance and
  the no-steady-state threshold.
- `kirchhoff_profile_radial(r, *, r_inner, r_outer, inner_temperature_c,
  outer_temperature_c, critical_temperature_c, k_moist_w_per_m_k,
  k_dry_w_per_m_k)` - exact two-zone radial profile and heat rate.
- `drying_radial_profile(...)`, `drying_kirchhoff_check(...)` and
  `solve_steady_drying_cable(grid, current_a, *,
  include_resistance=True, initial_field_c=None, max_iterations=120,
  tolerance_k=1e-4)` - two-zone Picard solver; hysteresis is not modelled.
- `exact_drying_rating_buried(...)` - exact Kirchhoff isothermal-surface
  drying rating for the full buried geometry.

## `pdelab.ground_rating`

- `total_resistance_for_resistivity(soil_resistivity_k_m_per_w)`,
  `conductor_resistance_at(temperature_c)` and
  `allowable_current(ground_temperature_c, total_resistance_k_m_per_w, *,
  max_conductor_temperature_c=None)` - steady current at the 90 °C limit.
- `headroom_summary(hourly_allowable_a, fixed_allowable_a, *,
  hours_per_step=1.0)` (includes `mean_gain_current_percent`),
  `fixed_temperature_comparison(ground_temperature_c, fixed_temperature_c,
  total_resistance_k_m_per_w)`, `monthly_summary(...)` and `daily_summary(...)`
  - fixed-versus-measured ground temperature statistics. The module note
  states that this is not a rating method for real installations.

## Small solve example

```python
import numpy as np
from pdelab import elliptic

xf = np.linspace(0.0, 1.0, 41)
yf = xf.copy()
bc = {side: ("dirichlet", 0.0)
      for side in ("left", "right", "bottom", "top")}
T = elliptic.solve_poisson(xf, yf, 1.0, 1.0, bc)
print(round(float(T[20, 20]), 4))
```

The printed centre value is about `0.0736`, close to the continuum maximum
`0.07367` of the exact solution with zero Dirichlet edges; the cell centres
are half a cell inside the domain.

## Exercises

1. Which function solves the steady equation on a non-uniform tensor grid?
2. Which function returns the exact plucked-string series?
3. How do you ask for Robin sides in `solve_sandbox_temperature`?
4. Which function loads the packaged measurements and which returns the
   hourly Potsdam record?
5. What exact check functions are available for the heat equation, the
   soil model and the drying Kirchhoff profile?
6. Which function returns the cyclic rating factor ingredients from a cable
   step response?

<details>
<summary>Short answers</summary>

1. `solve_poisson` (or `build_cartesian_system` for time stepping).
2. `plucked_string_fourier`.
3. Use `boundary="sides_robin"` and supply `wall_h` and `ambient_c`.
4. `pdelab.data.load_sandbox_measurements()` and
   `pdelab.data.load_potsdam_soil_temperature()`.
5. `mode_decay_1d`, `mode_decay_2d`, `erfc_similarity`,
   `periodic_surface_temperature`, `simulate_soil_temperature` against
   `erfc_similarity`, and `drying_kirchhoff_check`.
6. `pdelab.cable_transient.step_response` and
   `convolve_step_response`, combined with `solve_steady_cable`.

</details>
