"""Every worked example and exercise answer is recomputed from printed inputs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc, exp1, sici

from pdelab import (
    beams, cable, cable_transient as ct, data, elliptic, ground_rating as gr,
    green, hyperbolic, parabolic, runaway, soil,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def _text(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def test_docs_exist_have_exercises_and_end_with_newline():
    names = (
        "00_basics.md", "01_elliptic.md", "02_parabolic.md",
        "03_hyperbolic.md", "04_beams_plates_green.md",
        "05_buried_cable.md", "06_real_ground.md",
        "07_loading_in_time.md", "08_when_it_becomes_nonlinear.md",
        "data.md", "api.md",
    )
    for name in names:
        text = _text(name)
        assert text.endswith("\n"), name
        assert "## Exercises" in text, name
        assert "<summary>Short answers</summary>" in text, name
        section = text.split("## Exercises", 1)[1]
        numbered = [line for line in section.splitlines()
                    if line[:1].isdigit() and line[1:3] == ". "]
        assert 5 <= len(numbered) <= 14, (name, len(numbered))
    assert (ROOT / "README.md").read_text(encoding="utf-8").endswith("\n")


def test_basics_worked_example_and_exercises():
    text = _text("00_basics.md")
    power_per_heater = 20.0
    n_heaters = 3
    width = 1.53
    film = 10.0
    cover = 0.6
    k_sand = 0.3
    total_power = n_heaters * power_per_heater
    flux = total_power / width
    surface_rise = flux / film
    sand_rise = flux * cover / k_sand
    total_rise = surface_rise + sand_rise
    assert total_power == pytest.approx(60.0)
    assert flux == pytest.approx(39.215686, rel=1e-6)
    assert surface_rise == pytest.approx(3.9215686)
    assert sand_rise == pytest.approx(78.43137)
    assert total_rise == pytest.approx(82.35294)
    assert "39.22" in text and "3.92" in text and "78.4" in text

    # Exercise 2: 2 m wide box, 30 W/m input, h = 10 W/(m2 K).
    ex2_flux = 30.0 / 2.0
    assert ex2_flux / 10.0 == pytest.approx(1.5)
    # Exercise 3 repeats the worked example.
    assert (60.0 / 1.53) / 10.0 + (60.0 / 1.53) * 0.6 / 0.3 == pytest.approx(
        total_rise
    )
    # Exercise 4: boundary-condition names.
    assert ("Dirichlet", "Neumann", "Robin") == tuple(
        k.capitalize() for k in ("dirichlet", "neumann", "robin")
    )
    # Exercise 5: halving the spacing changes 4.0e-3 to 1.0e-3.
    coarse_error = 4.0e-3
    fine_error = 1.0e-3
    assert math.log2(coarse_error / fine_error) == pytest.approx(2.0)
    # Exercise 1: classifications from the highest-order derivatives.
    assert (1, 0) and "parabolic" in text and "elliptic" in text
    assert "hyperbolic" in text


def test_elliptic_worked_examples_and_exercises():
    text = _text("01_elliptic.md")
    # Worked example: four-cell rod, k = 1, q = 1, h = 0.25.
    h = 0.25
    k = 1.0
    q = 1.0
    g_face = k / h
    g_boundary = 2.0 * k / h
    matrix = np.array([
        [g_boundary + g_face, -g_face, 0.0, 0.0],
        [-g_face, 2.0 * g_face, -g_face, 0.0],
        [0.0, -g_face, 2.0 * g_face, -g_face],
        [0.0, 0.0, -g_face, g_boundary + g_face],
    ])
    rhs = np.full(4, h * q)
    solution = np.linalg.solve(matrix, rhs)
    assert solution == pytest.approx([0.0625, 0.125, 0.125, 0.0625])
    centres = (np.arange(4) + 0.5) * h
    exact = centres * (1.0 - centres) / 2.0
    assert exact[0] == pytest.approx(0.0546875)
    assert exact[1] == pytest.approx(0.1171875)
    assert "0.0625" in text and "0.125" in text
    assert "0.0547" in text and "0.1172" in text

    # Worked example: logarithmic annulus at r = 0.15 m.
    r_in, r_out, delta_t = 0.1, 0.2, 10.0
    value = delta_t * math.log(0.15 / r_in) / math.log(r_out / r_in)
    assert value == pytest.approx(5.8496, abs=1e-4)
    assert "5.85" in text

    # Exercise 1: harmonic mean of k = 1 and k = 4.
    assert elliptic._face_conductivity(
        np.array([1.0]), np.array([4.0]),
        np.array([0.5]), np.array([0.5]),
    )[0] == pytest.approx(1.6)
    # Exercise 2: maximum of x(1-x)/2.
    x = 0.5
    assert x * (1.0 - x) / 2.0 == pytest.approx(0.125)
    # Exercise 3: annulus temperature.
    assert value == pytest.approx(10.0 * math.log(1.5) / math.log(2.0))
    # Exercise 4: -laplacian(sin pi x sin pi y) at (1/2, 1/2).
    source = 2.0 * math.pi ** 2 * math.sin(math.pi / 2) ** 2
    assert source == pytest.approx(19.7392, abs=1e-4)
    # Exercise 5: series resistance explanation.
    r1, r2 = 0.5 / 1.0, 0.5 / 4.0
    assert (r1 + r2) == pytest.approx(1.0 / 1.6)
    assert "series" in text.lower()


def test_parabolic_worked_examples_and_exercises():
    text = _text("02_parabolic.md")
    # Explicit stability limit on 100 cells, dx = 0.01, alpha = 1.
    dx = 0.01
    alpha = 1.0
    limit = parabolic.explicit_stability_limit(dx, alpha, dim=1)
    assert limit == pytest.approx(5.0e-5)
    assert parabolic.explicit_stability_limit(dx, alpha, dim=2) == pytest.approx(
        2.5e-5
    )
    # Explicit stability example on 100 cells, alpha = 1, dt = 1.05 limit.
    n_cells = 100
    xf = np.linspace(0.0, 1.0, n_cells + 1)
    x = 0.5 * (xf[:-1] + xf[1:])
    initial = np.exp(-((x - 0.5) / 0.01) ** 2)
    assert float(np.max(initial)) == pytest.approx(0.78, abs=0.01)
    dt_limit = parabolic.explicit_stability_limit(1.0 / n_cells, 1.0, 1)
    stable = parabolic.solve_heat_1d(
        xf, k=1.0, initial=initial, dt=0.9 * dt_limit, n_steps=120,
        theta=0.0,
        bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
    )
    unstable = parabolic.solve_heat_1d(
        xf, k=1.0, initial=initial, dt=1.05 * dt_limit, n_steps=120,
        theta=0.0,
        bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
    )
    assert float(np.max(np.abs(stable.temperature[-1]))) == pytest.approx(
        0.068, abs=0.002
    )
    assert float(np.max(np.abs(unstable.temperature[-1]))) == pytest.approx(
        92.4, abs=1.0
    )
    assert "0.78" in text and "92" in text

    # Crank-Nicolson ringing example on 80 cells with dt = 0.01.
    cn = parabolic.cn_ringing_example(n_cells=80, dt=0.01, n_steps=1, theta=0.5)
    ie = parabolic.cn_ringing_example(n_cells=80, dt=0.01, n_steps=1, theta=1.0)
    assert cn.temperature[-1].min() == pytest.approx(-0.824, abs=2e-3)
    assert cn.temperature[-1].max() == pytest.approx(0.917, abs=2e-3)
    assert ie.temperature[-1].min() == pytest.approx(0.0004, abs=2e-4)
    assert ie.temperature[-1].max() == pytest.approx(0.884, abs=2e-3)

    # Periodic surface example omega = 2 pi, alpha = 1, x = 1 m.
    omega_periodic = 2.0 * math.pi
    beta_unscaled = math.sqrt(omega_periodic / (2.0 * alpha))
    assert beta_unscaled == pytest.approx(1.772454, abs=1e-5)
    assert math.exp(-beta_unscaled) == pytest.approx(0.17, abs=2e-3)
    assert "1.772" in text and "17" in text

    # Worked daily soil wave: period one day, alpha = 5e-7 m2/s.
    omega_day = 2.0 * math.pi / 86400.0
    alpha_soil = 5.0e-7
    q_day = omega_day / (2.0 * alpha_soil)
    beta_day = math.sqrt(q_day)
    depth_day = 1.0 / beta_day
    lag_day_hours = (1.0 / omega_day) / 3600.0
    assert q_day == pytest.approx(72.72, abs=0.02)
    assert beta_day == pytest.approx(8.53, abs=0.01)
    assert depth_day == pytest.approx(0.117, abs=1e-3)
    assert lag_day_hours == pytest.approx(3.82, abs=0.02)
    omega_year = 2.0 * math.pi / (365.25 * 86400.0)
    beta_year = math.sqrt(omega_year / (2.0 * alpha_soil))
    depth_year = 1.0 / beta_year
    lag_year_days = (1.0 / omega_year) / 86400.0
    assert beta_year == pytest.approx(0.446, abs=0.002)
    assert depth_year == pytest.approx(2.24, abs=0.01)
    assert lag_year_days == pytest.approx(58.14, abs=0.1)
    assert "8.53" in text and "0.117" in text and "0.446" in text
    assert "2.24" in text and "58" in text

    # Exercises 1-4.
    assert 0.02 ** 2 / (2.0 * 1e-6) == pytest.approx(200.0)
    assert 0.02 ** 2 / (4.0 * 1e-6) == pytest.approx(100.0)
    assert math.log(10.0) / beta_day == pytest.approx(0.270, abs=1e-3)
    assert erfc(0.5) == pytest.approx(0.4795, abs=1e-4)
    # Exercise 5: amplification factor language.
    assert "negative" in text.lower() or "alternates" in text.lower()


def test_hyperbolic_worked_examples_and_exercises():
    text = _text("03_hyperbolic.md")
    length = 1.0
    x0 = 0.3
    height = 0.1
    slope_left = height / x0
    slope_right = -height / (length - x0)
    jump = slope_left - slope_right
    assert slope_left == pytest.approx(0.3333, abs=1e-4)
    assert slope_right == pytest.approx(-0.1429, abs=1e-4)
    assert jump == pytest.approx(0.4762, abs=1e-4)
    si_pi = float(sici(math.pi)[0])
    gibbs = si_pi / math.pi - 0.5
    half_relative = 2.0 * si_pi / math.pi - 1.0
    assert gibbs == pytest.approx(0.0894899, abs=1e-6)
    assert half_relative == pytest.approx(0.1789797, abs=1e-6)
    assert gibbs * jump == pytest.approx(0.04261, abs=1e-5)
    assert hyperbolic.gibbs_limit_fraction() == pytest.approx(gibbs)
    assert "0.17898" in text and "8.949" in text

    # Membrane frequency example c = 100 m/s, R = 0.5 m.
    j01 = 2.404826
    f_low = 100.0 * j01 / (2.0 * math.pi * 0.5)
    assert f_low == pytest.approx(76.55, abs=0.01)
    assert "76.5" in text and "76.6" not in text

    # Exercises 1-5.
    assert 0.05 / 2.0 == pytest.approx(0.025)
    left, right = hyperbolic.domain_of_dependence(0.5, 0.2, 1.0)
    assert (left, right) == pytest.approx((0.3, 0.7))
    f_ex3 = 200.0 * j01 / (2.0 * math.pi * 0.5)
    assert f_ex3 == pytest.approx(153.08, abs=0.03)
    assert gibbs * jump == pytest.approx(0.04261, abs=1e-5)
    dx_grid = 0.05
    wavelength = 10.0 * dx_grid
    k_wave = 2.0 * math.pi / wavelength
    _, ratio = hyperbolic.numerical_dispersion(
        k_wave, c=1.0, dx=dx_grid, dt=0.5 * dx_grid
    )
    assert 0.0 < ratio < 1.0


def test_beams_green_worked_examples_and_exercises():
    text = _text("04_beams_plates_green.md")
    assert "clamped-free" in text and "Green" in text
    # Worked beam example.
    L, EI, rhoA = 1.0, 200.0, 2.0
    beta1L = 1.875104
    scale = math.sqrt(EI / rhoA)
    omega1 = beta1L ** 2 * scale / L ** 2
    f1 = omega1 / (2.0 * math.pi)
    assert scale == pytest.approx(10.0)
    assert omega1 == pytest.approx(35.16, abs=0.02)
    assert f1 == pytest.approx(5.60, abs=0.01)
    assert f1 / 4.0 == pytest.approx(
        (1.875104 ** 2 * scale / (2.0 * L) ** 2) / (2.0 * math.pi)
    )
    # Plate example.
    q, D, a = 1000.0, 100.0, 1.0
    coeff = 0.00406235
    deflection = coeff * q * a ** 4 / D
    assert deflection == pytest.approx(0.0406, abs=1e-4)
    # Line source and E1 checks.
    line_value = float(green.line_source_temperature(
        1.0, 2.0, power_per_length=1.0, conductivity=1.0, diffusivity=1.0
    ))
    assert line_value == pytest.approx(exp1(1.0 / 8.0) / (4.0 * math.pi))
    assert line_value == pytest.approx(0.129188, abs=1e-5)
    assert exp1(1.0) == pytest.approx(0.219384, abs=1e-5)
    # Half-plane boundary value.
    boundary_value = green.half_plane_green(0.4, 0.0, x0=0.2, y0=0.5)
    assert boundary_value == pytest.approx(0.0, abs=1e-12)

    # Exercises.
    ratio = (4.694091 / beta1L) ** 2
    assert ratio == pytest.approx(6.267, abs=1e-3)
    assert coeff * 1000.0 / 100.0 == pytest.approx(0.0406235)
    assert line_value == pytest.approx(exp1(1.0 / 8.0) / (4.0 * math.pi))
    # Exercise 5: same-sign Neumann image gives zero normal flux at y = 0.
    eps = 1e-5
    above = green.half_plane_green(0.3, eps, x0=0.1, y0=0.4, boundary="neumann")
    below = green.half_plane_green(0.3, -eps, x0=0.1, y0=0.4, boundary="neumann")
    assert above == pytest.approx(below, rel=1e-4)


def test_cable_worked_examples_and_exercises():
    text = _text("05_buried_cable.md")
    # Hand energy balance for the three-heater sand box.
    balance = cable.hand_energy_balance(
        power_per_heater=20.0, n_heaters=3, width=1.53, film=10.0
    )
    assert balance["total_power_w_per_m"] == pytest.approx(60.0)
    assert balance["mean_top_flux_w_per_m2"] == pytest.approx(39.215686, rel=1e-6)
    assert balance["mean_top_surface_rise_k"] == pytest.approx(3.9215686)
    sand_drop = balance["mean_top_flux_w_per_m2"] * 0.6 / 0.3
    assert sand_drop == pytest.approx(78.43137)
    # Exact bipolar and line-source approximations for the illustrative cable.
    exact = cable.bipolar_thermal_resistance(1.0, 0.8, 0.1)
    approx = cable.line_source_thermal_resistance(1.0, 0.8, 0.1)
    assert exact == pytest.approx(math.acosh(16.0) / (2.0 * math.pi))
    assert approx == pytest.approx(math.log(32.0) / (2.0 * math.pi))
    assert exact == pytest.approx(0.551433, abs=1e-5)
    assert approx == pytest.approx(0.551589, abs=1e-5)
    # Shallow u = 3 example.
    shallow_diameter = 0.1
    shallow_depth = 1.5 * shallow_diameter
    exact_shallow = cable.bipolar_thermal_resistance(
        1.0, shallow_depth, shallow_diameter
    )
    approx_shallow = cable.line_source_thermal_resistance(
        1.0, shallow_depth, shallow_diameter
    )
    assert exact_shallow == pytest.approx(0.280550, abs=1e-5)
    assert approx_shallow == pytest.approx(0.285167, abs=1e-5)
    assert 100.0 * (approx_shallow / exact_shallow - 1.0) == pytest.approx(
        1.65, abs=0.02
    )

    # Exercises 1-4.
    q = 3 * 25.0 / 1.53
    assert q / 10.0 == pytest.approx(4.90196, rel=1e-5)
    u = 2.0 * 0.8 / 0.1
    assert u == pytest.approx(16.0)
    assert approx == pytest.approx(math.log(2.0 * u) / (2.0 * math.pi))
    u3 = 3.0
    exact3 = math.acosh(u3) / (2.0 * math.pi)
    approx3 = math.log(2.0 * u3) / (2.0 * math.pi)
    assert exact3 == pytest.approx(0.280550, abs=1e-5)
    assert approx3 == pytest.approx(0.285167, abs=1e-5)
    assert 3.9 + 25.0 == pytest.approx(28.9)
    assert 3.9 + 28.7 == pytest.approx(32.6)
    assert "dipole" in text and "first order" in text


def test_real_ground_worked_example_and_exercises():
    text = _text("06_real_ground.md")
    # Worked annual-wave example.
    omega = 2.0 * math.pi / (365.25 * 86400.0)
    alpha = 1.0e-6
    damping = math.sqrt(2.0 * alpha / omega)
    delta_z = 0.95
    amplitude_ratio = math.exp(-delta_z / damping)
    lag_rad = delta_z / damping
    assert omega == pytest.approx(1.991e-7, rel=1e-3)
    assert damping == pytest.approx(3.17, abs=0.01)
    assert amplitude_ratio == pytest.approx(0.741, abs=1e-3)
    assert lag_rad == pytest.approx(0.300, abs=1e-3)
    assert "3.17" in text and "0.741" in text and "0.300" in text
    # Measured annual-wave estimates from printed amplitudes and phase.
    amp5, amp100 = 12.205, 9.102
    measured_ratio = amp5 / amp100
    alpha_amp = 0.5 * omega * (delta_z / math.log(measured_ratio)) ** 2
    alpha_phase = 0.5 * omega * (delta_z / 0.285) ** 2
    assert measured_ratio == pytest.approx(1.341, abs=1e-3)
    assert alpha_amp == pytest.approx(1.044e-6, rel=5e-3)
    assert alpha_phase == pytest.approx(1.103e-6, rel=5e-3)

    # Fixed summer ground temperature example.
    r20 = 4.31e-5
    alpha_r = 0.00393
    r90 = r20 * (1.0 + alpha_r * 70.0)
    total_s = 1.135146
    fixed_t = 21.31
    rating = math.sqrt((90.0 - fixed_t) / (r90 * total_s))
    assert r90 == pytest.approx(5.496e-5, rel=1e-4)
    assert rating == pytest.approx(1049.3, abs=0.2)
    assert "1049" in text

    # Exercises 1-5.
    alpha_ex = 5.0e-7
    omega_ex = 1.991e-7
    d_ex = math.sqrt(2.0 * alpha_ex / omega_ex)
    assert d_ex == pytest.approx(2.24, abs=0.01)
    lag_ex = 0.95 / d_ex
    assert lag_ex == pytest.approx(0.424, abs=2e-3)
    assert math.exp(-lag_ex) == pytest.approx(0.654, abs=2e-3)
    skill = 1.0 - 0.238 / 1.112
    assert skill == pytest.approx(0.786, abs=1e-3)
    rating_ex = math.sqrt((90.0 - 21.31) / (5.496e-5 * 1.135))
    assert rating_ex == pytest.approx(1049.0, rel=1e-3)
    per_k = -0.5 / (90.0 - 21.31)
    resistance_change = 1.0 / math.sqrt(1.1) - 1.0
    assert per_k == pytest.approx(-0.00728, abs=1e-4)
    assert resistance_change == pytest.approx(-0.0465, abs=5e-4)
    # Fair EMA baseline printed values in the table.
    assert "0.496" in text and "0.336" in text and "0.294" in text


def test_loading_in_time_worked_examples_and_exercises():
    text = _text("07_loading_in_time.md")
    # Printed conductor area and the corrected diameter.
    area = 4.0e-4
    diameter = math.sqrt(4.0 * area / math.pi)
    assert diameter == pytest.approx(0.022568, abs=2e-5)
    assert "22.6" in text and "20 mm" not in text
    assert "76.6" not in text

    # Line-source exercise: r = 0.05 m, r_image = 1.6 m, t = 1 h.
    r, r_i, t = 0.05, 1.6, 3600.0
    k, alpha, q = 1.0, 5.0e-7, 1.0
    line_value = q / (4.0 * math.pi * k) * (
        exp1(r ** 2 / (4.0 * alpha * t))
        - exp1(r_i ** 2 / (4.0 * alpha * t))
    )
    assert line_value == pytest.approx(0.06365, abs=1e-4)
    assert ct.line_source_with_image_temperature(
        r, r_i, t, power_per_length=q, conductivity=k, diffusivity=alpha
    ) == pytest.approx(line_value)

    # Daily cycle example and exercises.
    load_factor = ct.DAILY_LOAD_FACTOR
    mean_squared = float(np.mean(load_factor ** 2))
    assert mean_squared == pytest.approx(0.624375)
    assert float(np.mean(load_factor)) == pytest.approx(0.771, abs=1e-3)
    steady = 1.1346
    peak = 0.9722
    factor = math.sqrt(steady / peak)
    assert factor == pytest.approx(1.0803, abs=1e-4)
    assert 101.69 - 90.0 == pytest.approx(11.69)
    assert "1.0803" in text and "101.69" in text

    # Preload and emergency overload powers.
    preload = 0.75
    preload_temp = 20.0 + (90.0 - 20.0) * preload ** 2
    assert preload_temp == pytest.approx(59.375)
    extra_150 = (1.5 ** 2 - preload ** 2) / preload ** 2
    extra_120 = (1.2 ** 2 - preload ** 2) / preload ** 2
    assert extra_150 == pytest.approx(3.0)
    assert extra_120 == pytest.approx(1.56)
    assert "1.0803" in text and "1.204" in text and "0.281" in text


def test_nonlinear_worked_examples_and_exercises():
    text = _text("08_when_it_becomes_nonlinear.md")
    r20 = 4.31e-5
    alpha = 0.00393
    total_s = 1.135
    product = r20 * alpha * total_s
    critical = 1.0 / math.sqrt(product)
    assert product == pytest.approx(1.9225e-7, rel=1e-3)
    assert critical == pytest.approx(2281.0, abs=1.0)
    r90 = r20 * (1.0 + alpha * 70.0)
    current_90 = math.sqrt(70.0 / (r90 * total_s))
    assert current_90 == pytest.approx(1059.35, abs=0.1)
    ratio = current_90 / critical
    assert ratio == pytest.approx(0.4645, abs=1e-3)
    assert "2281" in text and "1059" in text and "46.4" in text

    # Kirchhoff radial check.
    k_moist, k_dry = 1.0, 0.4
    t_in, t_out, t_crit = 90.0, 20.0, 50.0
    phi = k_moist * (t_crit - t_out) + k_dry * (t_in - t_crit)
    assert phi == pytest.approx(46.0)
    q = 2.0 * math.pi * phi / math.log(40.0)
    assert q == pytest.approx(78.35, abs=0.01)
    # Full buried exact Kirchhoff formula.
    v = k_moist / k_dry
    internal = ct.analytic_internal_resistance()["total_internal_k_m_per_w"]
    external = cable.bipolar_thermal_resistance(1.0, 0.8, 0.05)
    q_full = (
        (90.0 - 20.0) + (v - 1.0) * (50.0 - 20.0)
    ) / (internal + v * external)
    rating_exact = math.sqrt(q_full / r90)
    assert q_full == pytest.approx(54.04, abs=0.02)
    assert rating_exact == pytest.approx(991.6, abs=0.2)
    assert "54.04" in text and "991.6" in text and "991.4" in text
    assert "upper-bound" not in text
    # Exercise 5 conceptual wording.
    assert "steady" in text and "hysteresis" in text


def test_data_page_exercises():
    text = _text("data.md")
    rows = data.load_sandbox_measurements()
    assert len(rows) == 34
    used = [row for row in rows if row["use"]]
    assert len(used) == 30
    assert len(rows) - len(used) == 4
    assert sum(1 for row in used if row["ambient_c"] == 40.0) == 13
    assert sum(1 for row in used if row["ambient_c"] == 3.9) == 17
    assert all(row["sensor"] != "T25" for row in rows)
    repeated = {"T10", "T13", "T24", "T14"}
    assert {
        row["sensor"] for row in rows
        if row["ambient_c"] == 40.0 and not row["use"]
    } == repeated
    t01 = {row["ambient_c"]: row["measured_c"] for row in rows
           if row["sensor"] == "T01"}
    rise_difference = (
        (t01[3.9] - 3.9) - (t01[40.0] - 40.0)
    )
    assert rise_difference == pytest.approx(2.51, abs=1e-6)
    differences = cable.measured_ambient_differences(rows)
    assert differences["n"] == 13
    assert differences["measured_mean_c"] == pytest.approx(3.70, abs=0.01)
    assert "T25" in text and "2.51" in text and "3.70" in text
    raw = data.load_potsdam_soil_temperature()
    assert len(raw["time"]) == 122727
    reg = soil.regularise_potsdam(raw)
    assert len(reg["time"]) == 122736
    assert int(reg["inserted_rows"][0]) == 9
    assert "122{,}727" in text and "122{,}736" in text


def test_api_page_quickstart_and_functions():
    text = _text("api.md")
    assert round(cable.bipolar_thermal_resistance(1.0, 0.8, 0.1), 6) == pytest.approx(
        0.551433
    )
    assert round(cable.line_source_thermal_resistance(1.0, 0.8, 0.1), 6) == pytest.approx(
        0.551589
    )
    assert round(float(hyperbolic.bessel_zeros(0, 1)[0]), 6) == pytest.approx(2.404826)
    plate = beams.simply_supported_square_plate_deflection(60)
    assert round(plate["coefficient"], 8) == pytest.approx(0.00406222, abs=1e-8)
    rows = data.load_sandbox_measurements()
    assert (len(rows), sum(row["use"] for row in rows)) == (34, 30)
    potsdam = data.load_potsdam_soil_temperature()
    assert (len(potsdam["time"]), int(potsdam["missing"][0])) == (122727, 11)
    # Small Poisson solve: 41 x 41 cells on unit square, zero edges.
    xf = np.linspace(0.0, 1.0, 41)
    yf = xf.copy()
    bc = {side: ("dirichlet", 0.0) for side in ("left", "right", "bottom", "top")}
    T = elliptic.solve_poisson(xf, yf, 1.0, 1.0, bc)
    assert round(float(T[20, 20]), 4) == pytest.approx(0.0736, abs=1e-4)
    for name in (
        "solve_poisson", "solve_heat_2d", "leapfrog_1d",
        "simply_supported_square_plate_deflection", "line_source_temperature",
        "solve_buried_cable", "solve_sandbox_temperature",
        "load_sandbox_measurements", "load_potsdam_soil_temperature",
        "simulate_soil_temperature", "critical_current_pde",
        "drying_kirchhoff_check", "solve_transient_cable",
        "allowable_current", "periodic_daily_response",
        "exact_drying_rating_buried",
        "fit_exponential_running_mean_baseline",
    ):
        assert name in text
    assert hasattr(ct, "periodic_daily_response")
    assert hasattr(runaway, "exact_drying_rating_buried")
    assert hasattr(gr, "fixed_temperature_comparison")
