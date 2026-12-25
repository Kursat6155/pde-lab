"""Green functions for a point source in a half plane and a line source."""

from __future__ import annotations

import numpy as np
from scipy import special


def half_plane_green(
    x: np.ndarray | float,
    y: np.ndarray | float,
    *,
    x0: float,
    y0: float,
    conductivity: float = 1.0,
    boundary: str = "dirichlet",
) -> np.ndarray:
    """Two-dimensional Green function for a point source above a flat boundary.

    The domain is ``y > 0`` with a source at ``(x0, y0)``.  ``boundary`` is
    ``"dirichlet"`` (zero temperature on y=0, negative image) or
    ``"neumann"`` (zero flux on y=0, positive image).  For the Neumann case a
    common additive constant is chosen with reference distance
    ``y0``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x - x0, y - y0)
    ri = np.hypot(x - x0, y + y0)
    if boundary == "dirichlet":
        return np.log(ri / r) / (2.0 * np.pi * conductivity)
    if boundary == "neumann":
        return (
            -np.log(r / y0) - np.log(ri / y0)
        ) / (2.0 * np.pi * conductivity)
    raise ValueError("boundary must be 'dirichlet' or 'neumann'")


def point_source_3d(
    x: np.ndarray | float,
    y: np.ndarray | float,
    z: np.ndarray | float,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    z0: float = 0.0,
    conductivity: float = 1.0,
    boundary: str | None = None,
) -> np.ndarray:
    """Three-dimensional point-source Green function with optional image."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)
    value = 1.0 / r
    if boundary == "dirichlet":
        ri = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z + z0) ** 2)
        value -= 1.0 / ri
    elif boundary == "neumann":
        ri = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z + z0) ** 2)
        value += 1.0 / ri
    elif boundary is not None:
        raise ValueError("boundary must be None, 'dirichlet' or 'neumann'")
    return value / (4.0 * np.pi * conductivity)


def line_source_temperature(
    r: np.ndarray | float,
    t: np.ndarray | float,
    *,
    power_per_length: float = 1.0,
    conductivity: float = 1.0,
    diffusivity: float = 1.0,
) -> np.ndarray:
    """Temperature rise from a line source switched on at ``t = 0``.

    ``T = q / (4 pi k) E1(r^2 / (4 alpha t))`` in an infinite medium.
    """
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    if np.any(t <= 0):
        raise ValueError("time must be positive")
    return (
        power_per_length
        / (4.0 * np.pi * conductivity)
        * special.exp1(r ** 2 / (4.0 * diffusivity * t))
    )


def exponential_integral(x: np.ndarray | float) -> np.ndarray:
    """Exponential integral E1(x) for positive x."""
    return special.exp1(x)
