import math

import numpy as np
import pytest

from pdelab import elliptic


def test_manufactured_solution_converges_at_second_order():
    errors = []
    for n in (20, 40):
        xf = np.linspace(0.0, 1.0, n + 1)
        yf = xf.copy()
        xc = 0.5 * (xf[:-1] + xf[1:])
        yc = 0.5 * (yf[:-1] + yf[1:])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        bc = {
            "left": ("dirichlet", elliptic.manufactured_solution(np.zeros_like(yc), yc)[0]),
            "right": ("dirichlet", elliptic.manufactured_solution(np.ones_like(yc), yc)[0]),
            "bottom": ("dirichlet", elliptic.manufactured_solution(xc, np.zeros_like(xc))[0]),
            "top": ("dirichlet", elliptic.manufactured_solution(xc, np.ones_like(xc))[0]),
        }
        def k_fun(x, y):
            return elliptic.manufactured_solution(x, y)[1]

        def s_fun(x, y):
            return elliptic.manufactured_solution(x, y)[2]
        T = elliptic.solve_poisson(xf, yf, k_fun, s_fun, bc)
        exact = elliptic.manufactured_solution(X, Y)[0]
        errors.append(float(np.max(np.abs(T - exact))))
    assert errors[0] > errors[1]
    order = math.log(errors[0] / errors[1], 2.0)
    assert order == pytest.approx(2.0, abs=0.1)


def test_harmonic_face_mean_is_series_resistance():
    assert elliptic._face_conductivity(
        np.array([1.0]), np.array([4.0]), np.array([0.5]), np.array([0.5])
    )[0] == pytest.approx(1.6)
    assert elliptic._face_conductivity(
        np.array([2.0]), np.array([2.0]), np.array([0.2]), np.array([0.8])
    )[0] == pytest.approx(2.0)


def test_one_dimensional_dirichlet_neumann_and_robin():
    xf = np.linspace(0.0, 1.0, 201)
    T = elliptic.solve_poisson_1d(
        xf, 1.0, 1.0,
        {"left": ("dirichlet", 0.0), "right": ("neumann", 0.0)},
    )
    x = 0.5 * (xf[:-1] + xf[1:])
    exact = x - 0.5 * x ** 2
    assert np.max(np.abs(T - exact)) < 1e-3

    T_robin = elliptic.solve_poisson_1d(
        xf, 1.0, 1.0,
        {"left": ("dirichlet", 0.0), "right": ("robin", (2.0, 0.0))},
    )
    exact_robin = -0.5 * x ** 2 + (2.0 / 3.0) * x
    assert np.max(np.abs(T_robin - exact_robin)) < 1e-3


def test_laplace_rectangle_sine_and_constant_top():
    n = 40
    xf = np.linspace(0.0, 1.0, n + 1)
    yf = xf.copy()
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    bc = {
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
        "top": ("dirichlet", np.sin(np.pi * xc)),
    }
    T = elliptic.solve_poisson(xf, yf, 1.0, 0.0, bc)
    exact = elliptic.laplace_rectangle_sine(X, Y)
    assert np.max(np.abs(T - exact)) < 2e-3

    series = elliptic.laplace_rectangle_fourier(
        np.array([0.5]), np.array([0.5]), n_terms=999
    )[0]
    assert series == pytest.approx(0.25, abs=1e-6)


def test_radial_log_and_disc_solutions():
    rf = np.linspace(0.1, 2.0, 81)
    T = elliptic.solve_radial(
        rf, 1.0, 0.0,
        {"inner": ("dirichlet", 0.0), "outer": ("dirichlet", math.log(20.0))},
    )
    r = 0.5 * (rf[:-1] + rf[1:])
    assert np.max(np.abs(T - np.log(r / 0.1))) < 1e-10

    rf_disc = elliptic.radial_faces(0.0, 1.0, 80)
    T_disc = elliptic.solve_radial(
        rf_disc, 1.0, 1.0, {"outer": ("dirichlet", 0.0)}
    )
    r_disc = 0.5 * (rf_disc[:-1] + rf_disc[1:])
    exact = elliptic.poisson_disc(r_disc)
    assert np.max(np.abs(T_disc - exact)) < 1e-4
    assert 0.249 < np.max(np.abs(exact)) <= 0.2500001


def test_poisson_integral_formula():
    def boundary(phi):
        return 1.0 + 0.5 * np.cos(phi) + 0.25 * np.sin(2.0 * phi)

    value = elliptic.poisson_integral_disc(boundary, 0.4, 0.7, n_quad=1024)
    exact = 1.0 + 0.5 * 0.4 * math.cos(0.7) + 0.25 * 0.4 ** 2 * math.sin(1.4)
    assert value == pytest.approx(exact, abs=1e-12)


def test_boundary_rhs_tracks_changing_ambient_without_reassembly():
    xf = np.linspace(0.0, 1.0, 11)
    yf = np.linspace(0.0, 1.0, 11)
    bc = {
        "left": ("dirichlet", 20.0),
        "right": ("dirichlet", 20.0),
        "bottom": ("dirichlet", 20.0),
        "top": ("robin", (10.0, 20.0)),
    }
    sys = elliptic.build_cartesian_system(xf, yf, 1.0, 1.0, bc)
    T1 = elliptic.solve_poisson(xf, yf, 1.0, 1.0, bc)
    bc2 = {
        "left": ("dirichlet", 5.0),
        "right": ("dirichlet", 5.0),
        "bottom": ("dirichlet", 5.0),
        "top": ("robin", (10.0, 5.0)),
    }
    from scipy.sparse.linalg import spsolve

    T2 = np.asarray(spsolve(sys.matrix, sys.rhs(bc2))).reshape(10, 10)
    assert np.max(np.abs((T1 - T2) - 15.0)) < 1e-10


def test_constant_top_on_non_square_rectangle_off_centre():
    width, height = 1.2, 0.8
    nx, ny = 48, 32
    xf = np.linspace(0.0, width, nx + 1)
    yf = np.linspace(0.0, height, ny + 1)
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    bc = {
        "left": ("dirichlet", 0.0),
        "right": ("dirichlet", 0.0),
        "bottom": ("dirichlet", 0.0),
        "top": ("dirichlet", 1.0),
    }
    T = elliptic.solve_poisson(xf, yf, 1.0, 0.0, bc)
    errors = []
    for i, j in ((12, 8), (28, 14), (36, 6), (18, 24)):
        exact = elliptic.laplace_rectangle_fourier(
            np.array([xc[i]]), np.array([yc[j]]),
            width=width, height=height, n_terms=999,
        )[0]
        errors.append(abs(T[i, j] - exact))
    assert max(errors) < 3e-4
    assert max(errors) > 1e-6
