"""Theta-scheme solvers for the heat equation in 1D, 2D and radial geometry.

The spatial operator is the same finite-volume operator as in
:mod:`pdelab.elliptic`.  Boundary values may be functions of time.  The module
contains no plotting or file access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import elliptic
from .elliptic import System


@dataclass
class HeatTrace:
    """Stored time levels of a heat equation solve."""

    times: np.ndarray
    temperature: np.ndarray
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    r: np.ndarray | None = None


def _eval_value(value: Any, t: float) -> Any:
    if callable(value):
        return value(t)
    return value


def _eval_bc(bc: dict[str, Any] | None, t: float) -> dict[str, Any]:
    if not bc:
        return {}
    out: dict[str, Any] = {}
    for side, spec in bc.items():
        if isinstance(spec, str):
            out[side] = spec
            continue
        kind = str(spec[0]).lower()
        if kind == "robin":
            pair = spec[1]
            out[side] = (kind, (_eval_value(pair[0], t), _eval_value(pair[1], t)))
        else:
            out[side] = (kind, _eval_value(spec[1], t))
    return out


def _initial_array(initial: Any, shape: tuple[int, ...],
                   coordinates: tuple[np.ndarray, ...]) -> np.ndarray:
    if callable(initial):
        if len(shape) == 1:
            arr = np.asarray(initial(coordinates[0]), dtype=float)
        else:
            X, Y = np.meshgrid(coordinates[0], coordinates[1], indexing="ij")
            arr = np.asarray(initial(X, Y), dtype=float)
        if arr.shape != shape:
            arr = np.broadcast_to(arr, shape).astype(float)
        return arr.copy()
    arr = np.asarray(initial, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape != shape:
        raise ValueError(f"initial array has shape {arr.shape}, expected {shape}")
    return arr.copy()


def _capacity_array(capacity: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(capacity, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape != shape:
        raise ValueError(f"capacity has shape {arr.shape}, expected {shape}")
    if np.any(arr <= 0):
        raise ValueError("capacity must be positive")
    return arr.copy()


def _theta_stepper(
    sys: System,
    *,
    initial: np.ndarray,
    dt: float,
    n_steps: int,
    theta: float,
    capacity: np.ndarray,
    bc: dict[str, Any] | None,
    store_every: int,
) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 0 or n_steps < 1:
        raise ValueError("dt and n_steps must be positive")
    if not (0.0 <= theta <= 1.0):
        raise ValueError("theta must lie in [0, 1]")
    if store_every < 1:
        raise ValueError("store_every must be >= 1")
    u = initial.ravel().copy()
    mass = capacity.ravel() * sys.volume.ravel()
    A = sys.matrix
    if theta == 0.0:
        inv_mass = 1.0 / mass
        history = [u.copy()]
        times = [0.0]
        for step in range(1, n_steps + 1):
            t_old = (step - 1) * dt
            b_old = sys.rhs(_eval_bc(bc, t_old))
            u = u + dt * inv_mass * (b_old - A @ u)
            if step % store_every == 0 or step == n_steps:
                history.append(u.copy())
                times.append(step * dt)
        return np.array(times), np.array(history)
    M = sparse.diags(mass)
    lhs = (M + dt * theta * A).tocsc()
    lu = splu(lhs)
    rhs_matrix = M - dt * (1.0 - theta) * A
    history = [u.copy()]
    times = [0.0]
    for step in range(1, n_steps + 1):
        t_old = (step - 1) * dt
        t_new = step * dt
        b_old = sys.rhs(_eval_bc(bc, t_old))
        b_new = sys.rhs(_eval_bc(bc, t_new))
        rhs = rhs_matrix @ u + dt * (theta * b_new + (1.0 - theta) * b_old)
        u = lu.solve(rhs)
        if step % store_every == 0 or step == n_steps:
            history.append(u.copy())
            times.append(t_new)
    return np.array(times), np.array(history)


def solve_heat_1d(
    x_faces: np.ndarray,
    *,
    k: Any,
    initial: Any,
    dt: float,
    n_steps: int,
    theta: float = 0.5,
    capacity: Any = 1.0,
    bc: dict[str, Any] | None = None,
    source: Any = 0.0,
    store_every: int = 1,
) -> HeatTrace:
    """Solve ``capacity * dT/dt = d/dx(k dT/dx) + source``."""
    xf = np.asarray(x_faces, dtype=float)
    xc = 0.5 * (xf[:-1] + xf[1:])
    shape = (len(xc),)
    sys = elliptic.build_cartesian_system_1d(xf, k, source, bc)
    u0 = _initial_array(initial, shape, (xc,))
    cap = _capacity_array(capacity, shape)
    times, history = _theta_stepper(
        sys, initial=u0, dt=dt, n_steps=n_steps, theta=theta,
        capacity=cap, bc=bc, store_every=store_every,
    )
    return HeatTrace(times=times, temperature=history.reshape((len(times),) + shape),
                     x=xc)


def solve_heat_2d(
    x_faces: np.ndarray,
    y_faces: np.ndarray,
    *,
    k: Any,
    initial: Any,
    dt: float,
    n_steps: int,
    theta: float = 0.5,
    capacity: Any = 1.0,
    bc: dict[str, Any] | None = None,
    source: Any = 0.0,
    store_every: int = 1,
) -> HeatTrace:
    """Solve ``capacity * dT/dt = div(k grad T) + source`` on a tensor grid."""
    xf = np.asarray(x_faces, dtype=float)
    yf = np.asarray(y_faces, dtype=float)
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    shape = (len(xc), len(yc))
    sys = elliptic.build_cartesian_system(xf, yf, k, source, bc)
    u0 = _initial_array(initial, shape, (xc, yc))
    cap = _capacity_array(capacity, shape)
    times, history = _theta_stepper(
        sys, initial=u0, dt=dt, n_steps=n_steps, theta=theta,
        capacity=cap, bc=bc, store_every=store_every,
    )
    return HeatTrace(
        times=times,
        temperature=history.reshape((len(times),) + shape),
        x=xc,
        y=yc,
    )


def solve_heat_radial(
    r_faces: np.ndarray,
    *,
    k: Any,
    initial: Any,
    dt: float,
    n_steps: int,
    theta: float = 0.5,
    capacity: Any = 1.0,
    bc: dict[str, Any] | None = None,
    source: Any = 0.0,
    geometry: str = "cylinder",
    store_every: int = 1,
) -> HeatTrace:
    """Solve the radial heat equation with ``geometry`` cylinder or sphere."""
    rf = np.asarray(r_faces, dtype=float)
    rc = 0.5 * (rf[:-1] + rf[1:])
    shape = (len(rc),)
    sys = elliptic.build_radial_system(rf, k, source, bc, geometry)
    u0 = _initial_array(initial, shape, (rc,))
    cap = _capacity_array(capacity, shape)
    times, history = _theta_stepper(
        sys, initial=u0, dt=dt, n_steps=n_steps, theta=theta,
        capacity=cap, bc=bc, store_every=store_every,
    )
    return HeatTrace(times=times, temperature=history.reshape((len(times),) + shape),
                     r=rc)


# ---------------------------------------------------------------------------
# Exact solutions and stability helpers
# ---------------------------------------------------------------------------


def mode_decay_1d(x: np.ndarray, t: np.ndarray, k: float = 1.0,
                  capacity: float = 1.0, length: float = 1.0) -> np.ndarray:
    """Exact decay of ``sin(pi x / L)`` with zero Dirichlet ends."""
    alpha = k / capacity
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if t.ndim == 1:
        t = t[:, None]
    return np.exp(-alpha * (np.pi / length) ** 2 * t) * np.sin(
        np.pi * x[None, :] / length
    )


def mode_decay_2d(x: np.ndarray, y: np.ndarray, t: np.ndarray, k: float = 1.0,
                  capacity: float = 1.0, length: float = 1.0) -> np.ndarray:
    """Exact decay of a two-dimensional sine mode."""
    alpha = k / capacity
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    mode = np.sin(np.pi * x[:, None] / length) * np.sin(
        np.pi * y[None, :] / length
    )
    t_arr = np.atleast_1d(t)
    result = (
        np.exp(-2.0 * alpha * (np.pi / length) ** 2 * t_arr)[:, None, None]
        * mode[None, :, :]
    )
    return result[0] if t.ndim == 0 else result


def erfc_similarity(x: np.ndarray, t: np.ndarray | float, alpha: float = 1.0,
                    surface_temperature: float = 1.0) -> np.ndarray:
    """Similarity solution of a half space with a sudden surface change."""
    from scipy.special import erfc

    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if np.any(t <= 0):
        raise ValueError("time must be positive")
    return surface_temperature * erfc(x / (2.0 * np.sqrt(alpha * t)))


def periodic_surface_temperature(
    x: np.ndarray,
    t: np.ndarray,
    omega: float = 1.0,
    alpha: float = 1.0,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Damped thermal wave caused by a cosine surface temperature."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    beta = np.sqrt(omega / (2.0 * alpha))
    return amplitude * np.exp(-beta * x) * np.cos(omega * t - beta * x)


def explicit_stability_limit(dx: float, alpha: float, dim: int = 1) -> float:
    """Largest stable time step for forward Euler in 1D or 2D."""
    if dx <= 0 or alpha <= 0 or dim not in (1, 2):
        raise ValueError("dx, alpha and dim must be valid")
    return dx ** 2 / (2.0 * alpha * dim)


def cn_ringing_example(
    n_cells: int = 80,
    dt: float = 0.01,
    n_steps: int = 1,
    theta: float = 0.5,
) -> HeatTrace:
    """Run a step initial condition with Crank-Nicolson (or another theta)."""
    xf = np.linspace(0.0, 1.0, n_cells + 1)
    initial = np.where(0.5 * (xf[:-1] + xf[1:]) < 0.5, 1.0, 0.0)
    return solve_heat_1d(
        xf,
        k=1.0,
        initial=initial,
        dt=dt,
        n_steps=n_steps,
        theta=theta,
        bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
    )
