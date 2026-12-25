"""Wave equation, vibrating string, Gibbs phenomenon and circular membrane.

All functions are pure numerical helpers without plotting or file access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import integrate, linalg, special


@dataclass
class WaveTrace:
    """Stored time levels of a one-dimensional wave solve."""

    times: np.ndarray
    x: np.ndarray
    displacement: np.ndarray


def leapfrog_1d(
    x: np.ndarray,
    *,
    c: float,
    initial: Any,
    velocity: Any = 0.0,
    dt: float,
    n_steps: int,
    bc_left: Any = 0.0,
    bc_right: Any = 0.0,
    store_every: int = 1,
) -> WaveTrace:
    """Solve ``u_tt = c^2 u_xx`` with second-order leapfrog in time and space.

    ``x`` is a uniform nodal grid including both ends.  ``initial`` and
    ``velocity`` may be arrays or callables of ``x``.  Boundary values may be
    scalars or callables of time.  The Courant number ``c dt / dx`` must not
    exceed one.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 3:
        raise ValueError("x must be a 1D nodal array with at least 3 points")
    h = np.diff(x)
    if np.any(h <= 0) or not np.allclose(h, h[0], rtol=1e-10):
        raise ValueError("leapfrog_1d needs a uniform grid")
    dx = float(h[0])
    courant = abs(c) * dt / dx
    if courant > 1.0 + 1e-12:
        raise ValueError(
            f"Courant number {courant:.4f} exceeds 1; the scheme is unstable"
        )
    if n_steps < 1 or dt <= 0:
        raise ValueError("dt and n_steps must be positive")
    if store_every < 1:
        raise ValueError("store_every must be >= 1")

    def initial_values(spec: Any) -> np.ndarray:
        if callable(spec):
            arr = np.asarray(spec(x), dtype=float)
            return np.broadcast_to(arr, x.shape).astype(float).copy()
        arr = np.asarray(spec, dtype=float)
        if arr.ndim == 0:
            return np.full_like(x, float(arr))
        if arr.shape != x.shape:
            raise ValueError("initial/velocity array has wrong shape")
        return arr.copy()

    def boundary_value(spec: Any, t: float) -> float:
        return float(spec(t)) if callable(spec) else float(spec)

    u0 = initial_values(initial)
    v0 = initial_values(velocity)
    u_prev = u0.copy()
    u_curr = u0.copy()
    r2 = (c * dt / dx) ** 2
    # second-order Taylor start for the first step
    u_next = u0.copy()
    u_next[1:-1] = (
        u0[1:-1]
        + dt * v0[1:-1]
        + 0.5 * r2 * (u0[2:] - 2.0 * u0[1:-1] + u0[:-2])
    )
    u_next[0] = boundary_value(bc_left, dt)
    u_next[-1] = boundary_value(bc_right, dt)

    history = [u0.copy()]
    times = [0.0]
    if n_steps >= 1:
        if 1 % store_every == 0 or n_steps == 1:
            history.append(u_next.copy())
            times.append(dt)
    u_prev, u_curr = u0, u_next
    v0_use = v0
    _ = v0_use
    for step in range(2, n_steps + 1):
        new = np.empty_like(u_curr)
        new[1:-1] = (
            2.0 * u_curr[1:-1]
            - u_prev[1:-1]
            + r2 * (u_curr[2:] - 2.0 * u_curr[1:-1] + u_curr[:-2])
        )
        t = step * dt
        new[0] = boundary_value(bc_left, t)
        new[-1] = boundary_value(bc_right, t)
        u_prev, u_curr = u_curr, new
        if step % store_every == 0 or step == n_steps:
            history.append(u_curr.copy())
            times.append(t)
    return WaveTrace(times=np.array(times), x=x, displacement=np.array(history))


def d_alembert(
    x: np.ndarray,
    t: np.ndarray | float,
    *,
    c: float,
    initial: Callable[[np.ndarray], np.ndarray],
    velocity: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Exact d'Alembert solution on the real line."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    xb, tb = np.broadcast_arrays(x, t)
    out = 0.5 * (
        np.asarray(initial(xb - c * tb), dtype=float)
        + np.asarray(initial(xb + c * tb), dtype=float)
    )
    if velocity is not None:
        flat = np.ravel(out).copy()
        xflat = np.ravel(xb)
        tflat = np.ravel(tb)
        for idx in range(flat.size):
            a = xflat[idx] - c * tflat[idx]
            b = xflat[idx] + c * tflat[idx]
            integral, _ = integrate.quad(lambda s: float(velocity(np.array(s))), a, b)
            flat[idx] += integral / (2.0 * c)
        out = flat.reshape(out.shape)
    return out


def d_alembert_displacement(
    x: np.ndarray, t: np.ndarray | float, c: float,
    initial: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Exact d'Alembert solution for zero initial velocity."""
    return d_alembert(x, t, c=c, initial=initial, velocity=None)


def cfl_number(c: float, dt: float, dx: float) -> float:
    """Courant number ``c dt / dx``."""
    return abs(c) * dt / dx


def numerical_dispersion(
    k: np.ndarray | float, *, c: float, dx: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return numerical angular frequency and phase-speed ratio for leapfrog."""
    k = np.asarray(k, dtype=float)
    r = c * dt / dx
    if r > 1.0:
        raise ValueError("unstable Courant number")
    omega = (2.0 / dt) * np.arcsin(r * np.sin(0.5 * k * dx))
    ratio = np.where(k != 0, omega / (c * k), 1.0)
    return omega, ratio


def characteristic_lines(
    x_starts: np.ndarray | float, c: float, t_max: float, n_points: int = 101
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return straight characteristic lines through space-time."""
    starts = np.atleast_1d(np.asarray(x_starts, dtype=float))
    t = np.linspace(0.0, t_max, n_points)
    lines = []
    for x0 in starts:
        lines.append((x0 + c * t, t))
        lines.append((x0 - c * t, t))
    return lines


def domain_of_dependence(x: float, t: float, c: float) -> tuple[float, float]:
    """Interval of initial data that reaches ``(x, t)``."""
    return x - c * t, x + c * t


def plucked_string_initial(
    x: np.ndarray, *, x0: float = 0.3, length: float = 1.0, height: float = 0.1
) -> np.ndarray:
    """Triangular shape of a string plucked at ``x0``."""
    x = np.asarray(x, dtype=float)
    return np.where(
        x <= x0,
        height * x / x0,
        height * (length - x) / (length - x0),
    )


def plucked_string_coefficients(
    n_terms: int, *, x0: float = 0.3, length: float = 1.0, height: float = 0.1
) -> np.ndarray:
    """Sine-series coefficients of the triangular plucked string."""
    n = np.arange(1, n_terms + 1, dtype=float)
    return (
        2.0
        * height
        * length ** 2
        * np.sin(n * np.pi * x0 / length)
        / (n ** 2 * np.pi ** 2 * x0 * (length - x0))
    )


def plucked_string_fourier(
    x: np.ndarray,
    t: np.ndarray | float,
    *,
    c: float = 1.0,
    x0: float = 0.3,
    length: float = 1.0,
    height: float = 0.1,
    n_terms: int = 100,
) -> np.ndarray:
    """Fourier series of the plucked string released from rest."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    xb, tb = np.broadcast_arrays(x, t)
    out = np.zeros(xb.shape)
    for n in range(1, n_terms + 1):
        coeff = (
            2.0
            * height
            * length ** 2
            * np.sin(n * np.pi * x0 / length)
            / (n ** 2 * np.pi ** 2 * x0 * (length - x0))
        )
        out += (
            coeff
            * np.sin(n * np.pi * xb / length)
            * np.cos(n * np.pi * c * tb / length)
        )
    return out


def plucked_string_slope_fourier(
    x: np.ndarray,
    t: np.ndarray | float,
    *,
    c: float = 1.0,
    x0: float = 0.3,
    length: float = 1.0,
    height: float = 0.1,
    n_terms: int = 100,
) -> np.ndarray:
    """Derivative of the Fourier series; its jump shows Gibbs overshoot."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    xb, tb = np.broadcast_arrays(x, t)
    out = np.zeros(xb.shape)
    for n in range(1, n_terms + 1):
        coeff = (
            2.0
            * height
            * length ** 2
            * np.sin(n * np.pi * x0 / length)
            / (n ** 2 * np.pi ** 2 * x0 * (length - x0))
        )
        factor = n * np.pi / length
        out += (
            coeff
            * factor
            * np.cos(n * np.pi * xb / length)
            * np.cos(n * np.pi * c * tb / length)
        )
    return out


def gibbs_limit_fraction() -> float:
    """Gibbs overshoot as a fraction of the jump: 8.949 %."""
    si_pi, _ = special.sici(np.pi)
    return float(si_pi / np.pi - 0.5)


def gibbs_partial_sum_fraction(n_terms: int, n_points: int = 20001) -> float:
    """Overshoot fraction of a sine series of a sign function."""
    x = np.linspace(0.0, np.pi, n_points)
    y = np.zeros_like(x)
    for n in range(1, n_terms + 1, 2):
        y += (4.0 / (n * np.pi)) * np.sin(n * x)
    return float((y.max() - 1.0) / 2.0)


def plucked_slope_gibbs_fraction(
    n_terms: int = 200,
    *,
    x0: float = 0.3,
    length: float = 1.0,
    height: float = 0.1,
    n_points: int = 40001,
) -> float:
    """Overshoot of the plucked-string slope series relative to its jump."""
    x = np.linspace(0.0, length, n_points)
    slope = plucked_string_slope_fourier(
        x, 0.0, x0=x0, length=length, height=height, n_terms=n_terms
    )
    max_slope = max(height / x0, height / (length - x0))
    jump = height / x0 + height / (length - x0)
    return float((slope.max() - max_slope) / jump)


def bessel_zeros(m: int, n: int = 3) -> np.ndarray:
    """First ``n`` positive zeros of the Bessel function J_m."""
    if m < 0 or n < 1:
        raise ValueError("m >= 0 and n >= 1 required")
    return special.jn_zeros(m, n)


def membrane_frequencies(
    wave_speed: float, radius: float, n_radial: int = 1,
    m_values: tuple[int, ...] = (0, 1, 2),
) -> list[dict[str, float]]:
    """Natural frequencies ``c j_{m,n} / (2 pi R)`` of a circular membrane."""
    out = []
    for m in m_values:
        zeros = bessel_zeros(m, n_radial)
        for n, zero in enumerate(zeros, start=1):
            out.append(
                {
                    "m": int(m),
                    "n": int(n),
                    "bessel_zero": float(zero),
                    "frequency_hz": float(wave_speed * zero / (2.0 * np.pi * radius)),
                }
            )
    return out


def radial_eigenvalues(
    n_cells: int, *, radius: float = 1.0, m: int = 0, n_modes: int = 3
) -> np.ndarray:
    """Lowest radial eigenvalues of the circular membrane by finite differences."""
    if n_cells < 8 or radius <= 0 or m < 0 or n_modes < 1:
        raise ValueError("invalid radial eigenvalue parameters")
    if m == 0:
        h = radius / n_cells
        rf = np.arange(n_cells + 1) * h
        rc = (np.arange(n_cells) + 0.5) * h
        A = np.zeros((n_cells, n_cells))
        weights = rc * h
        for i in range(n_cells):
            g_left = rf[i] / h if i > 0 else 0.0
            g_right = rf[i + 1] / h if i < n_cells - 1 else rf[n_cells] / (0.5 * h)
            A[i, i] = g_left + g_right
            if i > 0:
                A[i, i - 1] = -g_left
            if i < n_cells - 1:
                A[i, i + 1] = -g_right
        vals = linalg.eigh(A, np.diag(weights), eigvals_only=True,
                           subset_by_index=[0, n_modes - 1])
        return np.sqrt(vals)
    h = radius / n_cells
    r = np.arange(1, n_cells) * h
    n = n_cells - 1
    A = np.zeros((n, n))
    for i in range(n):
        ri = r[i]
        A[i, i] = 2.0 / h ** 2 + m ** 2 / ri ** 2
        if i > 0:
            A[i, i - 1] = -1.0 / h ** 2 + 1.0 / (2.0 * h * ri)
        if i < n - 1:
            A[i, i + 1] = -1.0 / h ** 2 - 1.0 / (2.0 * h * ri)
    ev = linalg.eigvals(A)
    ev = ev[np.abs(ev.imag) < 1e-7 * np.maximum(1.0, np.abs(ev.real))]
    vals = np.sort(ev.real)
    vals = vals[vals > 1e-8][:n_modes]
    return np.sqrt(vals)


def reflected_characteristic_path(
    x0: float,
    direction: int,
    c: float,
    t_max: float,
    *,
    length: float = 1.0,
    n_points: int = 401,
) -> tuple[np.ndarray, np.ndarray]:
    """Path of one characteristic from ``(x0, 0)`` with boundary reflections.

    ``direction`` is +1 or -1.  The line reflects at ``x = 0`` and
    ``x = length``.  Returns time and position arrays.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1")
    if c <= 0 or t_max < 0 or length <= 0 or n_points < 2:
        raise ValueError("invalid characteristic parameters")
    t = np.linspace(0.0, float(t_max), n_points)
    raw = float(x0) + direction * float(c) * t
    folded = length - np.abs(np.mod(raw, 2.0 * length) - length)
    return t, folded
