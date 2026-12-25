import numpy as np
import pytest
from scipy.special import exp1

from pdelab import beams, green


def test_clamped_free_beam_roots():
    roots = beams.clamped_free_beam_beta_lengths(320, n_modes=3)
    expected = np.array([1.8751040687, 4.6940911330, 7.8547574382])
    assert np.max(np.abs(roots - expected)) < 5e-4
    assert roots[0] < roots[1] < roots[2]

    freqs = beams.clamped_free_beam_frequencies(
        320, length=2.0, flexural_rigidity=4.0, mass_per_length=1.0,
        n_modes=1,
    )
    expected_omega = roots[0] ** 2 / 4.0 * 2.0
    assert freqs["omega_rad_per_s"][0] == pytest.approx(expected_omega, rel=1e-4)

    x, shape = beams.beam_mode_shape(80, mode=1)
    assert shape[0] == 0.0
    assert np.max(np.abs(shape)) == pytest.approx(1.0)
    assert len(x) == len(shape)


def test_square_plate_two_poisson_deflection():
    result = beams.simply_supported_square_plate_deflection(80)
    assert result["coefficient"] == pytest.approx(0.00406235, abs=1e-6)
    scaled = beams.simply_supported_square_plate_deflection(
        40, side=2.0, load=3.0, rigidity=5.0
    )
    expected = 0.00406235 * 3.0 * 2.0 ** 4 / 5.0
    assert scaled["centre_deflection"] == pytest.approx(expected, rel=2e-3)


def test_half_plane_green_function_and_images():
    xs = np.linspace(0.0, 1.0, 21)
    boundary = green.half_plane_green(xs, np.zeros_like(xs), x0=0.4, y0=0.5)
    assert np.max(np.abs(boundary)) < 1e-14

    value = green.half_plane_green(0.5, 0.7, x0=0.4, y0=0.5)
    r = np.hypot(0.1, 0.2)
    ri = np.hypot(0.1, 1.2)
    assert value == pytest.approx(np.log(ri / r) / (2 * np.pi), rel=1e-12)

    near = green.half_plane_green(0.4 + 1e-3, 0.5, x0=0.4, y0=0.5)
    assert near > 0
    point_3d = green.point_source_3d(0.0, 0.0, 1.0, x0=0.0, y0=0.0, z0=0.0)
    assert point_3d == pytest.approx(1.0 / (4 * np.pi))


def test_line_source_exponential_integral():
    value = green.line_source_temperature(
        1.0, 2.0, power_per_length=1.0, conductivity=1.0, diffusivity=1.0
    )
    assert value == pytest.approx(exp1(1.0 / 8.0) / (4 * np.pi), rel=1e-12)
    assert value == pytest.approx(0.1291881077, abs=1e-9)
    assert green.exponential_integral(1.0) == pytest.approx(0.2193839344, abs=1e-9)
    with pytest.raises(ValueError):
        green.line_source_temperature(1.0, 0.0)
