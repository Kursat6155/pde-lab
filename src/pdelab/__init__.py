"""pde-lab: classical partial differential equations checked against exact solutions.

Public modules
--------------
- :mod:`pdelab.elliptic` - finite-volume Poisson and Laplace solvers.
- :mod:`pdelab.parabolic` - theta-scheme heat equation solvers.
- :mod:`pdelab.hyperbolic` - wave equation, string, membrane and Gibbs checks.
- :mod:`pdelab.beams` - beam free vibrations and square plate deflection.
- :mod:`pdelab.green` - Green functions and line-source temperature.
- :mod:`pdelab.cable` - buried cable thermal resistance and sand box model.
- :mod:`pdelab.soil` - one-dimensional heat conduction in real ground.
- :mod:`pdelab.cable_transient` - time-dependent cable loading.
- :mod:`pdelab.runaway` - nonlinear conductor resistance and drying soil.
- :mod:`pdelab.ground_rating` - fixed versus measured ground temperature.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import (
    beams, cable, cable_transient, data, elliptic, green, ground_rating,
    hyperbolic, parabolic, runaway, soil,
)

__all__ = [
    "__version__",
    "beams",
    "cable",
    "cable_transient",
    "data",
    "elliptic",
    "green",
    "ground_rating",
    "hyperbolic",
    "parabolic",
    "runaway",
    "soil",
]
