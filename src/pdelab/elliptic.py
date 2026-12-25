"""Finite-volume solvers for Poisson and Laplace equations.

The module contains no plotting or file access.  All functions are pure
numerical helpers that work on NumPy arrays and SciPy sparse matrices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

BOUNDARY_TYPES = ("dirichlet", "neumann", "robin")
SIDES = ("left", "right", "bottom", "top")


def _as_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape == shape:
        return arr.copy()
    raise ValueError(f"{name} has shape {arr.shape}, expected {shape} or scalar")


def _face_conductivity(k_left: np.ndarray, k_right: np.ndarray,
                       d_left: np.ndarray, d_right: np.ndarray) -> np.ndarray:
    """Distance-weighted harmonic mean between two cell conductivities."""
    return (d_left + d_right) / (d_left / k_left + d_right / k_right)


def normalise_bc(spec: Any) -> tuple[str, Any]:
    """Return ``(kind, payload)`` for a boundary condition.

    Accepted forms are ``("dirichlet", value)``, ``("neumann", flux)`` where
    flux is the outward heat flux, and ``("robin", (h, ambient))``.
    """
    if isinstance(spec, str):
        kind = spec.lower()
        if kind == "dirichlet":
            return "dirichlet", 0.0
        if kind == "neumann":
            return "neumann", 0.0
        if kind == "robin":
            return "robin", (0.0, 0.0)
        raise ValueError(f"unknown boundary type {spec!r}")
    kind = str(spec[0]).lower()
    if kind not in BOUNDARY_TYPES:
        raise ValueError(f"unknown boundary type {kind!r}")
    if kind == "robin":
        pair = spec[1]
        if len(pair) != 2:
            raise ValueError("robin boundary needs (h, ambient)")
        return kind, (pair[0], pair[1])
    value = spec[1]
    if callable(value):
        return kind, value
    if np.ndim(value) > 0:
        return kind, np.asarray(value, dtype=float)
    return kind, float(value)


@dataclass
class System:
    """Assembled finite-volume system for ``-div(k grad u) = source``."""

    matrix: sparse.csr_matrix
    b_source: np.ndarray
    volume: np.ndarray
    boundary_terms: list[dict[str, Any]] = field(default_factory=list)
    """Metadata for boundary right-hand-side contributions."""

    def boundary_rhs(self, bc: dict[str, Any] | None) -> np.ndarray:
        bc = bc or {}
        rhs = self.b_source.copy()
        for term in self.boundary_terms:
            side = term["side"]
            spec = bc.get(side, ("neumann", 0.0))
            kind, value = normalise_bc(spec)
            if kind != term["kind"]:
                raise ValueError(
                    f"boundary {side!r} was assembled as {term['kind']}, got {kind}"
                )
            coeff = term["coeff"]
            idx = term["idx"]
            if kind == "dirichlet":
                rhs[idx] += coeff * np.asarray(value, dtype=float)
            elif kind == "robin":
                h, ambient = value
                if abs(h - term["h"]) > 1e-12 * max(1.0, abs(h)):
                    raise ValueError("Robin coefficient changed between time steps")
                rhs[idx] += coeff * np.asarray(ambient, dtype=float)
            else:
                rhs[idx] -= coeff * np.asarray(value, dtype=float)
        return rhs

    def rhs(self, bc: dict[str, Any] | None = None) -> np.ndarray:
        return self.boundary_rhs(bc)


def build_cartesian_system(
    x_faces: np.ndarray,
    y_faces: np.ndarray,
    k: Any,
    source: Any = 0.0,
    bc: dict[str, Any] | None = None,
) -> System:
    """Assemble a cell-centred finite-volume system on a tensor grid.

    ``x_faces`` and ``y_faces`` are strictly increasing face coordinates.
    ``k`` is conductivity, scalar or array of shape ``(nx, ny)``.  ``source``
    is volumetric heat generation, scalar, array or callable ``f(x, y)``.
    ``bc`` maps each of ``left``, ``right``, ``bottom`` and ``top`` to
    ``("dirichlet", value)``, ``("neumann", outward_flux)`` or
    ``("robin", (h, ambient))``.  Omitted sides are insulated.
    """
    xf = np.asarray(x_faces, dtype=float)
    yf = np.asarray(y_faces, dtype=float)
    if xf.ndim != 1 or yf.ndim != 1 or len(xf) < 2 or len(yf) < 2:
        raise ValueError("x_faces and y_faces must be 1D arrays of length >= 2")
    if np.any(np.diff(xf) <= 0) or np.any(np.diff(yf) <= 0):
        raise ValueError("grid faces must increase strictly")
    bc = {} if bc is None else dict(bc)
    dx = np.diff(xf)
    dy = np.diff(yf)
    nx, ny = len(dx), len(dy)
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    shape = (nx, ny)
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    if callable(k):
        k_arr = np.asarray(k(X, Y), dtype=float)
        if k_arr.shape != shape:
            k_arr = np.broadcast_to(k_arr, shape).astype(float)
        k_arr = k_arr.copy()
    else:
        k_arr = _as_array(k, shape, "k")
    if np.any(k_arr <= 0):
        raise ValueError("conductivity must be positive")
    if callable(source):
        s_arr = np.asarray(source(X, Y), dtype=float)
        if s_arr.shape != shape:
            s_arr = np.broadcast_to(s_arr, shape).astype(float)
    else:
        s_arr = _as_array(source, shape, "source")
    volume = dx[:, None] * dy[None, :]

    n = nx * ny
    diag = np.zeros(n)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    if nx > 1:
        ii = np.arange(nx - 1)[:, None]
        jj = np.arange(ny)[None, :]
        face_width = np.broadcast_to(dy[None, :], (nx - 1, ny))
        da = np.broadcast_to(0.5 * dx[:-1, None], (nx - 1, ny))
        db = np.broadcast_to(0.5 * dx[1:, None], (nx - 1, ny))
        kl = np.broadcast_to(k_arr[:-1, :], (nx - 1, ny))
        kr = np.broadcast_to(k_arr[1:, :], (nx - 1, ny))
        g = _face_conductivity(kl, kr, da, db) * face_width / (da + db)
        a_idx = (ii * ny + jj).astype(int)
        b_idx = ((ii + 1) * ny + jj).astype(int)
        diag += np.bincount(a_idx.ravel(), weights=g.ravel(), minlength=n)
        diag += np.bincount(b_idx.ravel(), weights=g.ravel(), minlength=n)
        rows.extend([a_idx.ravel(), b_idx.ravel()])
        cols.extend([b_idx.ravel(), a_idx.ravel()])
        vals.extend([-g.ravel(), -g.ravel()])

    if ny > 1:
        ii = np.arange(nx)[:, None]
        jj = np.arange(ny - 1)[None, :]
        face_width = np.broadcast_to(dx[:, None], (nx, ny - 1))
        da = np.broadcast_to(0.5 * dy[None, :-1], (nx, ny - 1))
        db = np.broadcast_to(0.5 * dy[None, 1:], (nx, ny - 1))
        kb = np.broadcast_to(k_arr[:, :-1], (nx, ny - 1))
        kt = np.broadcast_to(k_arr[:, 1:], (nx, ny - 1))
        g = _face_conductivity(kb, kt, da, db) * face_width / (da + db)
        a_idx = (ii * ny + jj).astype(int)
        b_idx = (ii * ny + jj + 1).astype(int)
        diag += np.bincount(a_idx.ravel(), weights=g.ravel(), minlength=n)
        diag += np.bincount(b_idx.ravel(), weights=g.ravel(), minlength=n)
        rows.extend([a_idx.ravel(), b_idx.ravel()])
        cols.extend([b_idx.ravel(), a_idx.ravel()])
        vals.extend([-g.ravel(), -g.ravel()])

    boundary_terms: list[dict[str, Any]] = []
    jj = np.arange(ny)
    ii = np.arange(nx)
    faces = [
        ("left", jj, k_arr[0, :], dy, 0.5 * dx[0],
         bc.get("left", ("neumann", 0.0))),
        ("right", (nx - 1) * ny + jj, k_arr[-1, :], dy, 0.5 * dx[-1],
         bc.get("right", ("neumann", 0.0))),
        ("bottom", ii * ny, k_arr[:, 0], dx, 0.5 * dy[0],
         bc.get("bottom", ("neumann", 0.0))),
        ("top", ii * ny + (ny - 1), k_arr[:, -1], dx, 0.5 * dy[-1],
         bc.get("top", ("neumann", 0.0))),
    ]
    for side, dof, k_cell, area, dist, spec in faces:
        kind, value = normalise_bc(spec)
        dof = np.asarray(dof, dtype=int)
        if kind == "dirichlet":
            coeff = k_cell * area / dist
            diag[dof] += coeff
        elif kind == "robin":
            h, _ = value
            h = float(h(0.0)) if callable(h) else float(h)
            coeff = area / (dist / k_cell + 1.0 / h)
            diag[dof] += coeff
        else:
            coeff = area.copy()
        term: dict[str, Any] = {
            "side": side, "kind": kind, "coeff": coeff, "idx": dof,
        }
        if kind == "robin":
            hval = value[0]
            term["h"] = float(hval(0.0)) if callable(hval) else float(hval)
        boundary_terms.append(term)

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    matrix = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()
    return System(matrix=matrix, b_source=s_arr.ravel() * volume.ravel(),
                  volume=volume, boundary_terms=boundary_terms)


def solve_poisson(
    x_faces: np.ndarray,
    y_faces: np.ndarray,
    k: Any,
    source: Any,
    bc: dict[str, Any],
) -> np.ndarray:
    """Solve ``-div(k grad T) = source`` and return ``T`` with shape (nx, ny)."""
    sys = build_cartesian_system(x_faces, y_faces, k, source, bc)
    rhs = sys.rhs(bc)
    sol = spsolve(sys.matrix, rhs)
    return np.asarray(sol, dtype=float).reshape(len(x_faces) - 1, len(y_faces) - 1)


def solve_laplace(
    x_faces: np.ndarray,
    y_faces: np.ndarray,
    k: Any,
    bc: dict[str, Any],
) -> np.ndarray:
    """Solve Laplace's equation (zero source)."""
    return solve_poisson(x_faces, y_faces, k, 0.0, bc)


def build_cartesian_system_1d(
    x_faces: np.ndarray,
    k: Any,
    source: Any = 0.0,
    bc: dict[str, Any] | None = None,
) -> System:
    """One-dimensional finite-volume system with unit cross-section."""
    xf = np.asarray(x_faces, dtype=float)
    if xf.ndim != 1 or len(xf) < 2:
        raise ValueError("x_faces must be 1D with length >= 2")
    if np.any(np.diff(xf) <= 0):
        raise ValueError("grid faces must increase strictly")
    bc = {} if bc is None else dict(bc)
    dx = np.diff(xf)
    nx = len(dx)
    xc = 0.5 * (xf[:-1] + xf[1:])
    if callable(k):
        k_arr = np.asarray(k(xc), dtype=float)
        if k_arr.shape != (nx,):
            k_arr = np.broadcast_to(k_arr, (nx,)).astype(float)
        k_arr = k_arr.copy()
    else:
        k_arr = _as_array(k, (nx,), "k")
    if np.any(k_arr <= 0):
        raise ValueError("conductivity must be positive")
    if callable(source):
        s_arr = np.asarray(source(xc), dtype=float)
        if s_arr.shape != (nx,):
            s_arr = np.broadcast_to(s_arr, (nx,)).astype(float)
    else:
        s_arr = _as_array(source, (nx,), "source")
    volume = dx.copy()
    b_source = s_arr * volume
    diag = np.zeros(nx)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    if nx > 1:
        da = 0.5 * dx[:-1]
        db = 0.5 * dx[1:]
        g = _face_conductivity(k_arr[:-1], k_arr[1:], da, db) / (da + db)
        idx = np.arange(nx - 1)
        diag += np.bincount(idx, weights=g, minlength=nx)
        diag += np.bincount(idx + 1, weights=g, minlength=nx)
        rows.extend([idx, idx + 1])
        cols.extend([idx + 1, idx])
        vals.extend([-g, -g])
    boundary_terms: list[dict[str, Any]] = []
    for side, dof, k_cell, dist, spec in [
        ("left", np.array([0]), k_arr[0], 0.5 * dx[0],
         bc.get("left", ("neumann", 0.0))),
        ("right", np.array([nx - 1]), k_arr[-1], 0.5 * dx[-1],
         bc.get("right", ("neumann", 0.0))),
    ]:
        kind, value = normalise_bc(spec)
        if kind == "dirichlet":
            coeff = k_cell / dist
            diag[dof] += coeff
        elif kind == "robin":
            h, _ = value
            coeff = 1.0 / (dist / k_cell + 1.0 / h)
            diag[dof] += coeff
        else:
            coeff = np.array([1.0])
        term: dict[str, Any] = {"side": side, "kind": kind, "coeff": coeff,
                                "idx": dof}
        if kind == "robin":
            hval = value[0]
            term["h"] = float(hval(0.0)) if callable(hval) else float(hval)
        boundary_terms.append(term)
    rows.append(np.arange(nx))
    cols.append(np.arange(nx))
    vals.append(diag)
    matrix = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nx, nx),
    ).tocsr()
    return System(matrix=matrix, b_source=b_source, volume=volume,
                  boundary_terms=boundary_terms)


def solve_poisson_1d(
    x_faces: np.ndarray,
    k: Any,
    source: Any,
    bc: dict[str, Any],
) -> np.ndarray:
    sys = build_cartesian_system_1d(x_faces, k, source, bc)
    return np.asarray(spsolve(sys.matrix, sys.rhs(bc)), dtype=float)


def radial_faces(r_inner: float, r_outer: float, n_cells: int,
                 growth: float = 1.0) -> np.ndarray:
    """Return radial cell faces, optionally geometrically stretched."""
    if r_inner < 0 or r_outer <= r_inner or n_cells < 1:
        raise ValueError("need 0 <= r_inner < r_outer and n_cells >= 1")
    if growth == 1.0:
        return np.linspace(r_inner, r_outer, n_cells + 1)
    if growth <= 0:
        raise ValueError("growth must be positive")
    steps = growth ** np.arange(n_cells)
    faces = np.concatenate([[0.0], np.cumsum(steps)])
    return r_inner + (r_outer - r_inner) * faces / faces[-1]


def build_radial_system(
    r_faces: np.ndarray,
    k: Any,
    source: Any = 0.0,
    bc: dict[str, Any] | None = None,
    geometry: str = "cylinder",
) -> System:
    """One-dimensional radial finite-volume system.

    ``geometry`` is ``"cylinder"`` (per metre length) or ``"sphere"``.
    Radial coordinate starts at ``r_faces[0]``, which may be zero.
    """
    rf = np.asarray(r_faces, dtype=float)
    if rf.ndim != 1 or len(rf) < 2:
        raise ValueError("r_faces must be 1D with length >= 2")
    if np.any(np.diff(rf) <= 0) or rf[0] < 0:
        raise ValueError("radial faces must increase strictly from r >= 0")
    if geometry not in ("cylinder", "sphere"):
        raise ValueError("geometry must be 'cylinder' or 'sphere'")
    bc = {} if bc is None else dict(bc)
    nr = len(rf) - 1
    rc = 0.5 * (rf[:-1] + rf[1:])
    if callable(k):
        k_arr = np.asarray(k(rc), dtype=float)
        if k_arr.shape != (nr,):
            k_arr = np.broadcast_to(k_arr, (nr,)).astype(float)
        k_arr = k_arr.copy()
    else:
        k_arr = _as_array(k, (nr,), "k")
    if np.any(k_arr <= 0):
        raise ValueError("conductivity must be positive")
    if geometry == "cylinder":
        volume = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    else:
        volume = (4.0 / 3.0) * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
    if callable(source):
        s_arr = np.asarray(source(rc), dtype=float)
        if s_arr.shape != (nr,):
            s_arr = np.broadcast_to(s_arr, (nr,)).astype(float)
    else:
        s_arr = _as_array(source, (nr,), "source")
    b_source = s_arr * volume
    diag = np.zeros(nr)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    if nr > 1:
        # exact radial resistance between cell centres: ln(r2/r1)/(2 pi k)
        r1 = rc[:-1]
        r2 = rc[1:]
        r_face = np.sqrt(r1 * r2) if geometry == "cylinder" else 0.5 * (r1 + r2)
        if geometry == "cylinder":
            g = 2.0 * np.pi / (
                np.log(r_face / r1) / k_arr[:-1]
                + np.log(r2 / r_face) / k_arr[1:]
            )
        else:
            g = 4.0 * np.pi / (
                (1.0 / r1 - 1.0 / r_face) / k_arr[:-1]
                + (1.0 / r_face - 1.0 / r2) / k_arr[1:]
            )
        idx = np.arange(nr - 1)
        diag += np.bincount(idx, weights=g, minlength=nr)
        diag += np.bincount(idx + 1, weights=g, minlength=nr)
        rows.extend([idx, idx + 1])
        cols.extend([idx + 1, idx])
        vals.extend([-g, -g])
    boundary_terms: list[dict[str, Any]] = []
    faces = [
        ("inner", np.array([0]), 0, k_arr[0], rf[0], rc[0] - rf[0],
         bc.get("inner", ("neumann", 0.0))),
        ("outer", np.array([nr - 1]), nr - 1, k_arr[-1], rf[-1], rf[-1] - rc[-1],
         bc.get("outer", ("neumann", 0.0))),
    ]
    for side, dof, ci, k_cell, r_face, _distance, spec in faces:
        kind, value = normalise_bc(spec)
        area = 2.0 * np.pi * r_face if geometry == "cylinder" else 4.0 * np.pi * r_face ** 2
        r_cell = rc[ci]
        inner_side = side == "inner"
        r_far, r_near = (r_cell, r_face) if inner_side else (r_face, r_cell)
        if geometry == "cylinder":
            if r_face == 0.0:
                resistance = 0.0
            else:
                resistance = np.log(r_far / r_near) / (2.0 * np.pi * k_cell)
        else:
            if r_face == 0.0:
                resistance = 0.0
            else:
                resistance = (1.0 / r_near - 1.0 / r_far) / (4.0 * np.pi * k_cell)
        if kind == "dirichlet":
            if resistance <= 0:
                raise ValueError("Dirichlet condition at r=0 is singular")
            coeff = np.array([1.0 / resistance])
            diag[dof] += coeff
        elif kind == "robin":
            h, _ = value
            conv = 1.0 / (h * area)
            coeff = np.array([1.0 / (resistance + conv)])
            diag[dof] += coeff
        else:
            coeff = np.array([area])
        term: dict[str, Any] = {"side": side, "kind": kind, "coeff": coeff,
                                "idx": dof}
        if kind == "robin":
            hval = value[0]
            term["h"] = float(hval(0.0)) if callable(hval) else float(hval)
        boundary_terms.append(term)
    rows.append(np.arange(nr))
    cols.append(np.arange(nr))
    vals.append(diag)
    matrix = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nr, nr),
    ).tocsr()
    return System(matrix=matrix, b_source=b_source, volume=volume,
                  boundary_terms=boundary_terms)


def solve_radial(
    r_faces: np.ndarray,
    k: Any,
    source: Any,
    bc: dict[str, Any],
    geometry: str = "cylinder",
) -> np.ndarray:
    """Solve the steady radial equation and return cell-centre values."""
    sys = build_radial_system(r_faces, k, source, bc, geometry)
    return np.asarray(spsolve(sys.matrix, sys.rhs(bc)), dtype=float)


# ---------------------------------------------------------------------------
# Exact reference solutions
# ---------------------------------------------------------------------------


def manufactured_solution(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Manufactured solution, variable conductivity and source.

    ``T = exp(x) sin(pi y)`` and ``k = 1.5 + 0.4 x - 0.2 y`` on the unit
    square.  Returns ``(T, k, source)`` for ``-div(k grad T) = source``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    t = np.exp(x) * np.sin(np.pi * y)
    tx = t
    ty = np.pi * np.exp(x) * np.cos(np.pi * y)
    k = 1.5 + 0.4 * x - 0.2 * y
    source = -(0.4 * tx - 0.2 * ty + k * (1.0 - np.pi ** 2) * t)
    return t, k, source


def laplace_rectangle_fourier(
    x: np.ndarray,
    y: np.ndarray,
    width: float = 1.0,
    height: float = 1.0,
    top_value: float = 1.0,
    n_terms: int = 199,
) -> np.ndarray:
    """Laplace solution on a rectangle with zero sides and constant top.

    The bottom, left and right sides are zero and the top side is
    ``top_value``.  The Fourier sine series is evaluated with stable
    exponential ratios.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.zeros(np.broadcast(x, y).shape)
    xb, yb = np.broadcast_arrays(x, y)
    for n in range(1, n_terms + 1, 2):
        a = n * np.pi / width
        ratio = (
            np.exp(a * (yb - height)) - np.exp(-a * (yb + height))
        ) / (1.0 - np.exp(-2.0 * a * height))
        out += (4.0 * top_value / (n * np.pi)) * np.sin(a * xb) * ratio
    return out


def laplace_rectangle_sine(
    x: np.ndarray, y: np.ndarray, width: float = 1.0, height: float = 1.0
) -> np.ndarray:
    """Laplace solution with top ``sin(pi x / width)`` and zero other sides."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a = np.pi / width
    return np.sin(a * x) * np.sinh(a * y) / np.sinh(a * height)


def poisson_disc(r: np.ndarray, radius: float = 1.0, source: float = 1.0,
                 k: float = 1.0) -> np.ndarray:
    """Radial solution of ``-div(k grad T) = source`` in a disc with T=0 edge."""
    r = np.asarray(r, dtype=float)
    return source * (radius ** 2 - r ** 2) / (4.0 * k)


def poisson_integral_disc(
    boundary_fn: Any,
    r: float,
    theta: float,
    radius: float = 1.0,
    n_quad: int = 512,
) -> float:
    """Poisson integral formula for a harmonic function inside a disc."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)
    values = np.asarray(boundary_fn(phi), dtype=float)
    if values.ndim == 0:
        values = np.full_like(phi, float(values))
    kernel = (radius ** 2 - r ** 2) / (
        radius ** 2 - 2.0 * radius * r * np.cos(theta - phi) + r ** 2
    )
    return float(np.mean(kernel * values))
