import math

import numpy as np
import pytest

from pdelab import parabolic


def test_explicit_stability_limit_formula():
    assert parabolic.explicit_stability_limit(0.01, 1.0, dim=1) == pytest.approx(5e-5)
    assert parabolic.explicit_stability_limit(0.01, 1.0, dim=2) == pytest.approx(2.5e-5)
    with pytest.raises(ValueError):
        parabolic.explicit_stability_limit(0.01, 1.0, dim=3)


def test_explicit_fails_above_stability_limit():
    n = 60
    xf = np.linspace(0.0, 1.0, n + 1)
    x = 0.5 * (xf[:-1] + xf[1:])
    dx = 1.0 / n
    limit = dx ** 2 / 2.0
    initial = np.exp(-((x - 0.5) / 0.01) ** 2)
    bc = {"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)}
    stable = parabolic.solve_heat_1d(
        xf, k=1.0, initial=initial, dt=0.9 * limit, n_steps=200,
        theta=0.0, bc=bc,
    )
    unstable = parabolic.solve_heat_1d(
        xf, k=1.0, initial=initial, dt=1.05 * limit, n_steps=200,
        theta=0.0, bc=bc,
    )
    assert np.max(np.abs(stable.temperature[-1])) < 0.1
    assert np.max(np.abs(unstable.temperature[-1])) > 1.0


def test_cn_ringing_on_step_and_implicit_euler_monotone():
    cn = parabolic.cn_ringing_example(n_cells=80, dt=0.01, n_steps=1, theta=0.5)
    ie = parabolic.cn_ringing_example(n_cells=80, dt=0.01, n_steps=1, theta=1.0)
    assert cn.temperature[-1].min() < -0.5
    assert cn.temperature[-1].max() < 1.0
    assert ie.temperature[-1].min() >= -1e-12
    assert ie.temperature[-1].max() <= 1.0 + 1e-12


def test_mode_decay_and_second_order():
    errors = []
    for n in (20, 40):
        xf = np.linspace(0.0, 1.0, n + 1)
        x = 0.5 * (xf[:-1] + xf[1:])
        dx = 1.0 / n
        dt = 0.25 * dx
        trace = parabolic.solve_heat_1d(
            xf, k=1.0, initial=np.sin(np.pi * x), dt=dt,
            n_steps=int(round(0.1 / dt)), theta=0.5,
            bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
        )
        exact = parabolic.mode_decay_1d(x, trace.times[-1])
        errors.append(float(np.max(np.abs(trace.temperature[-1] - exact))))
    assert errors[0] / errors[1] > 3.5
    assert errors[1] < 1e-3


def test_two_dimensional_mode_decay():
    n = 16
    xf = np.linspace(0.0, 1.0, n + 1)
    yf = xf.copy()
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    dx = 1.0 / n
    dt = 0.2 * dx ** 2
    bc = {side: ("dirichlet", 0.0)
          for side in ("left", "right", "bottom", "top")}
    trace = parabolic.solve_heat_2d(
        xf, yf, k=1.0, initial=np.sin(np.pi * X) * np.sin(np.pi * Y),
        dt=dt, n_steps=30, theta=0.5, bc=bc,
    )
    exact = parabolic.mode_decay_2d(xc, yc, trace.times[-1])
    assert np.max(np.abs(trace.temperature[-1] - exact)) < 1e-2


def test_erfc_similarity_and_periodic_surface():
    n = 120
    xf = np.linspace(0.0, 4.0, n + 1)
    x = 0.5 * (xf[:-1] + xf[1:])
    dx = 4.0 / n
    dt = dx / 10.0
    trace = parabolic.solve_heat_1d(
        xf, k=1.0, initial=0.0, dt=dt,
        n_steps=int(round(0.2 / dt)), theta=0.5,
        bc={"left": ("dirichlet", 1.0), "right": ("dirichlet", 0.0)},
    )
    exact = parabolic.erfc_similarity(x, trace.times[-1])
    assert np.max(np.abs(trace.temperature[-1] - exact)) < 2e-3

    omega = 2.0 * np.pi
    n_p = 64
    xf_p = np.linspace(0.0, 5.0, n_p + 1)
    x_p = 0.5 * (xf_p[:-1] + xf_p[1:])
    dt_p = 0.04 * 5.0 / n_p
    n_steps = int(round(2.0 / dt_p))
    dt_p = 2.0 / n_steps
    trace_p = parabolic.solve_heat_1d(
        xf_p, k=1.0,
        initial=parabolic.periodic_surface_temperature(x_p, 0.0, omega),
        dt=dt_p, n_steps=n_steps, theta=0.5,
        bc={"left": ("dirichlet", lambda t: math.cos(omega * t)),
            "right": ("neumann", 0.0)},
    )
    exact_p = parabolic.periodic_surface_temperature(x_p, trace_p.times[-1], omega)
    assert np.max(np.abs(trace_p.temperature[-1] - exact_p)) < 3e-3

    amplitude = parabolic.periodic_surface_temperature(
        np.array([0.0, 1.0]), np.array([0.0, 0.0]), omega=omega
    )
    beta = math.sqrt(math.pi)
    assert amplitude[1] == pytest.approx(math.exp(-beta) * math.cos(beta), rel=1e-10)


def test_capacity_and_radial_heat():
    n = 80
    rf = np.linspace(0.0, 1.0, n + 1)
    r = 0.5 * (rf[:-1] + rf[1:])
    trace = parabolic.solve_heat_radial(
        rf, k=1.0, initial=1.0 - r ** 2, dt=0.002, n_steps=20,
        theta=1.0, capacity=2.0, bc={"outer": ("dirichlet", 0.0)},
    )
    assert trace.temperature.shape == (21, n)
    assert np.all(np.isfinite(trace.temperature))
