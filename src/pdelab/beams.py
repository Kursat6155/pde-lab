"""Biharmonic problems: clamped-free beam and simply supported square plate."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from . import elliptic

CLAMPED_FREE_ROOTS = (1.875104068711961, 4.694091132974175, 7.854757438237613)


def clamped_free_beam_beta_lengths(
    n_cells: int = 160, *, length: float = 1.0, n_modes: int = 3
) -> np.ndarray:
    """Dimensionless roots ``beta L`` of a clamped-free Euler-Bernoulli beam.

    Uses a second-order five-point finite-difference stencil for the fourth
    derivative with clamped conditions at x=0 and free conditions at x=L.
    """
    if n_cells < 12 or length <= 0 or not (1 <= n_modes <= 6):
        raise ValueError("invalid beam discretisation parameters")
    n = n_cells
    M = np.zeros((n, n), dtype=float)

    def add(row: int, index: int, coeff: float) -> None:
        if 1 <= index <= n:
            M[row, index - 1] += coeff

    for row in range(n):
        i = row + 1
        terms = [
            (i - 2, 1.0),
            (i - 1, -4.0),
            (i, 6.0),
            (i + 1, -4.0),
            (i + 2, 1.0),
        ]
        for j, coeff in terms:
            if j == -1:
                add(row, 1, coeff)  # phi_{-1} = phi_1 from phi'(0)=0
            elif j == 0:
                continue  # phi_0 = 0
            elif j <= n:
                add(row, j, coeff)
            elif j == n + 1:
                # phi_{n+1} = 2 phi_n - phi_{n-1} from phi''(L)=0
                add(row, n, 2.0 * coeff)
                add(row, n - 1, -coeff)
            elif j == n + 2:
                # phi_{n+2} = 2 phi_{n+1} - 2 phi_{n-1} + phi_{n-2}
                add(row, n, 4.0 * coeff)
                add(row, n - 1, -4.0 * coeff)
                add(row, n - 2, coeff)
    ev = linalg.eigvals(M)
    ev = ev[np.abs(ev.imag) < 1e-7 * np.maximum(1.0, np.abs(ev.real))]
    positive = np.sort(ev.real)
    positive = positive[positive > 0.0]
    roots = positive[:n_modes] ** 0.25 * n
    return roots


def clamped_free_beam_frequencies(
    n_cells: int = 160,
    *,
    length: float = 1.0,
    flexural_rigidity: float = 1.0,
    mass_per_length: float = 1.0,
    n_modes: int = 3,
) -> dict[str, np.ndarray]:
    """Natural frequencies of a clamped-free beam from finite differences."""
    roots = clamped_free_beam_beta_lengths(
        n_cells, length=length, n_modes=n_modes
    )
    omega = roots ** 2 / length ** 2 * np.sqrt(flexural_rigidity / mass_per_length)
    return {
        "beta_l": roots,
        "omega_rad_per_s": omega,
        "frequency_hz": omega / (2.0 * np.pi),
    }


def interpolate_bilinear(
    x: np.ndarray, y: np.ndarray, values: np.ndarray, xq: float, yq: float
) -> float:
    """Bilinear interpolation on cell centres of a tensor grid."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i = int(np.searchsorted(x, xq) - 1)
    j = int(np.searchsorted(y, yq) - 1)
    i = max(0, min(i, len(x) - 2))
    j = max(0, min(j, len(y) - 2))
    tx = (xq - x[i]) / (x[i + 1] - x[i])
    ty = (yq - y[j]) / (y[j + 1] - y[j])
    return float(
        (1 - tx) * (1 - ty) * values[i, j]
        + tx * (1 - ty) * values[i + 1, j]
        + (1 - tx) * ty * values[i, j + 1]
        + tx * ty * values[i + 1, j + 1]
    )


def simply_supported_square_plate_deflection(
    n_cells: int = 60,
    *,
    side: float = 1.0,
    load: float = 1.0,
    rigidity: float = 1.0,
) -> dict[str, float]:
    """Centre deflection of a simply supported square plate by two Poisson solves.

    Solves ``div(grad phi) = -q/D`` and ``div(grad w) = -phi`` on
    ``[0, a] x [0, a]`` with zero Dirichlet values on all four sides.
    """
    if n_cells < 10 or side <= 0 or rigidity <= 0:
        raise ValueError("invalid plate parameters")
    xf = np.linspace(0.0, side, n_cells + 1)
    yf = np.linspace(0.0, side, n_cells + 1)
    # our solver solves -div(k grad u) = source.  For div(phi) = -q/D,
    # -div(phi) = q/D.
    bc = {name: ("dirichlet", 0.0) for name in ("left", "right", "bottom", "top")}
    phi = elliptic.solve_poisson(xf, yf, 1.0, load / rigidity, bc)
    # div(w) = -phi -> -div(w) = phi
    w = elliptic.solve_poisson(xf, yf, 1.0, phi, bc)
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    centre = interpolate_bilinear(xc, yc, w, 0.5 * side, 0.5 * side)
    return {
        "centre_deflection": centre,
        "coefficient": centre * rigidity / (load * side ** 4),
    }


def beam_mode_shape(n_cells: int = 160, mode: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return nodal positions and the finite-difference eigenvector of a mode."""
    n = n_cells
    M = np.zeros((n, n), dtype=float)
    for row in range(n):
        i = row + 1
        terms = [(i - 2, 1.0), (i - 1, -4.0), (i, 6.0), (i + 1, -4.0), (i + 2, 1.0)]
        for j, coeff in terms:
            if j == -1:
                M[row, 0] += coeff
            elif j == 0:
                continue
            elif j <= n:
                M[row, j - 1] += coeff
            elif j == n + 1:
                M[row, n - 1] += 2.0 * coeff
                M[row, n - 2] -= coeff
            elif j == n + 2:
                M[row, n - 1] += 4.0 * coeff
                M[row, n - 2] -= 4.0 * coeff
                M[row, n - 3] += coeff
    vals, vecs = linalg.eig(M)
    vals = vals[np.abs(vals.imag) < 1e-7 * np.maximum(1.0, np.abs(vals.real))]
    mask = vals.real > 0.0
    idx = np.argsort(vals.real[mask])
    selected = np.where(mask)[0][idx[mode - 1]]
    shape = np.real(vecs[:, selected])
    shape /= np.max(np.abs(shape))
    x = np.linspace(0.0, 1.0, n + 1)
    return x, np.concatenate([[0.0], shape])
