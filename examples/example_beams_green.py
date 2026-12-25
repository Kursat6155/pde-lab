"""Beam, plate and Green function reference checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdelab import beams, green

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    beam_roots = beams.clamped_free_beam_beta_lengths(320, n_modes=3)
    beam_errors = np.abs(beam_roots - np.asarray(beams.CLAMPED_FREE_ROOTS))
    plate = beams.simply_supported_square_plate_deflection(160)
    plate_reference = 0.00406235
    xs = np.linspace(0.0, 1.0, 21)
    boundary_values = green.half_plane_green(
        xs, np.zeros_like(xs), x0=0.4, y0=0.5
    )
    line_value = float(
        green.line_source_temperature(
            1.0, 2.0, power_per_length=1.0, conductivity=1.0, diffusivity=1.0
        )
    )
    results = {
        "beam": {
            "n_cells": 320,
            "numeric_beta_l": [float(v) for v in beam_roots],
            "reference_beta_l": list(beams.CLAMPED_FREE_ROOTS),
            "abs_errors": [float(v) for v in beam_errors],
        },
        "plate": {
            "n_cells": 160,
            "centre_deflection": plate["centre_deflection"],
            "coefficient": plate["coefficient"],
            "reference_coefficient": plate_reference,
            "abs_error": abs(plate["coefficient"] - plate_reference),
        },
        "green": {
            "half_plane_boundary_max_abs": float(np.max(np.abs(boundary_values))),
            "sample_point_value": float(
                green.half_plane_green(0.5, 0.7, x0=0.4, y0=0.5)
            ),
            "line_source_r1_t2": line_value,
            "exp1_at_1": float(green.exponential_integral(1.0)),
        },
    }
    (RESULTS / "beams_green_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(
        "Beam beta L:",
        ", ".join(f"{v:.6f}" for v in beam_roots),
        "; plate coefficient:",
        f"{plate['coefficient']:.8f}",
        "; Green boundary max:",
        f"{results['green']['half_plane_boundary_max_abs']:.1e}",
    )


if __name__ == "__main__":
    main()
