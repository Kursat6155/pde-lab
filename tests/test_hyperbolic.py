import math

import numpy as np
import pytest
from scipy.special import jn_zeros, sici

from pdelab import hyperbolic


def test_leapfrog_matches_dalembert_and_enforces_cfl():
    n = 160
    x = np.linspace(0.0, 1.0, n + 1)
    dx = 1.0 / n
    dt = 0.5 * dx
    def initial(z):
        return np.exp(-((z - 0.5) / 0.08) ** 2)
    trace = hyperbolic.leapfrog_1d(
        x, c=1.0, initial=initial, dt=dt,
        n_steps=int(round(0.2 / dt)), bc_left=0.0, bc_right=0.0,
    )
    exact = hyperbolic.d_alembert_displacement(x, trace.times[-1], 1.0, initial)
    assert np.max(np.abs(trace.displacement[-1] - exact)) < 2e-3
    assert hyperbolic.cfl_number(1.0, dt, dx) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        hyperbolic.leapfrog_1d(
            x, c=1.0, initial=initial, dt=1.2 * dx, n_steps=2
        )


def test_characteristics_and_dispersion():
    assert hyperbolic.domain_of_dependence(0.5, 0.2, 1.0) == pytest.approx((0.3, 0.7))
    lines = hyperbolic.characteristic_lines([0.5], 1.0, 0.4, n_points=11)
    assert len(lines) == 2
    assert lines[0][0][-1] == pytest.approx(0.9)
    assert lines[1][0][-1] == pytest.approx(0.1)

    _, ratio_small = hyperbolic.numerical_dispersion(
        0.01, c=1.0, dx=0.05, dt=0.025
    )
    _, ratio_short = hyperbolic.numerical_dispersion(
        20.0, c=1.0, dx=0.05, dt=0.025
    )
    assert ratio_small == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < ratio_short < 1.0


def test_plucked_string_and_gibbs_limit():
    x = np.array([0.1, 0.3, 0.6, 0.9])
    triangle = hyperbolic.plucked_string_initial(x, x0=0.3, length=1.0, height=0.1)
    assert triangle[0] == pytest.approx(0.1 * 0.1 / 0.3)
    assert triangle[2] == pytest.approx(0.1 * 0.4 / 0.7)
    series = hyperbolic.plucked_string_fourier(
        np.array([0.15, 0.3, 0.8]), 0.0, x0=0.3, n_terms=200
    )
    exact = np.array([0.05, 0.1, 0.1 * 0.2 / 0.7])
    assert np.max(np.abs(series - exact)) < 5e-3

    si_pi, _ = sici(np.pi)
    assert hyperbolic.gibbs_limit_fraction() == pytest.approx(si_pi / np.pi - 0.5)
    assert hyperbolic.gibbs_limit_fraction() == pytest.approx(0.089489872, abs=1e-8)
    assert hyperbolic.gibbs_partial_sum_fraction(200) == pytest.approx(
        hyperbolic.gibbs_limit_fraction(), abs=5e-4
    )
    assert hyperbolic.plucked_slope_gibbs_fraction(
        120, x0=0.3, length=1.0, height=0.1, n_points=12001
    ) == pytest.approx(hyperbolic.gibbs_limit_fraction(), abs=3e-3)


def test_membrane_bessel_zeros_and_eigenvalues():
    expected = [2.4048255577, 3.8317059702, 5.1356223018]
    for m, value in enumerate(expected):
        assert hyperbolic.bessel_zeros(m, 1)[0] == pytest.approx(value, abs=1e-8)
        numeric = hyperbolic.radial_eigenvalues(400, m=m, n_modes=1)[0]
        assert abs(numeric - value) < 2e-5
    assert np.allclose(hyperbolic.bessel_zeros(0, 3), jn_zeros(0, 3))

    modes = hyperbolic.membrane_frequencies(2.0, 0.5, n_radial=1, m_values=(0,))
    expected_frequency = 2.0 * expected[0] / (2.0 * math.pi * 0.5)
    assert modes[0]["frequency_hz"] == pytest.approx(expected_frequency)


def test_reflected_characteristic_path():
    t, x = hyperbolic.reflected_characteristic_path(
        0.3, 1, c=1.0, t_max=1.0, length=1.0, n_points=101
    )
    assert x[0] == pytest.approx(0.3)
    assert x[70] == pytest.approx(1.0)
    assert x[-1] == pytest.approx(0.7)
    t2, x2 = hyperbolic.reflected_characteristic_path(
        0.3, -1, c=1.0, t_max=0.5, length=1.0, n_points=51
    )
    assert x2[30] == pytest.approx(0.0)
    assert x2[-1] == pytest.approx(0.2)
