# PDE Lab: From a Vibrating String to a Buried Power Cable

A tested Python package that solves partial differential equations, from a vibrating string to the current a buried power cable can carry.

[![CI](https://github.com/Kursat6155/pde-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Kursat6155/pde-lab/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Partial differential equations, from a vibrating string to the current a buried
power cable can carry. Every solver is checked against an exact solution, and
the final models against real measurements.

**The question:** how far can one heat equation be trusted outside a textbook?

| Test on published measurements | Result |
| --- | --- |
| Heated sand box, side walls insulated as stated | mean absolute error **40.31 K** |
| Same equation, side walls held at room temperature | mean absolute error **1.62 K** (second test: 3.10 K) |
| Potsdam soil at 1 m depth, ten years not used for the fit | mean absolute error **0.238 K**, one fitted number |

Changing only the side-wall condition removes about 39 K of error in the sand
box. That condition was chosen after the stated one had failed, so this is a
diagnosis and not a blind prediction. For the soil, a running mean of the same input data reaches
0.336 K, and a calendar average 1.14 K.

![Sand box temperature maps for insulated and held sides and measured against modelled temperatures](docs/img/sandbox_temperature.png)

*Left and centre: the same box with two different side walls. Right: both
models against the measured temperatures.*

[Reading path](#reading-path) | [Install](#install) | [Quickstart](#quickstart) | [API](docs/api.md)

## What is inside

| Topic | What you can do | Checked against |
| --- | --- | --- |
| Steady heat (elliptic) | Poisson and Laplace on non-uniform grids, layered materials | manufactured solution, Fourier series, disc |
| Heat in time (parabolic) | explicit, implicit and Crank-Nicolson schemes | mode decay, erfc and periodic solutions |
| Waves (hyperbolic) | string, reflections, round membrane | d'Alembert, Gibbs overshoot 8.949 %, Bessel zero 2.404826 |
| Beams, plates, Green functions | natural frequencies, plate deflection, point sources | 1.875104, 0.00406235, exponential integral |
| Buried cable | external resistance, daily load, overload, drying soil | exact 0.551433 K m/W, numerical 0.551810 K m/W |
| Real ground | soil temperature at depth from the 5 cm record | 14 years of hourly measurements |

**What does the ground temperature mean for a cable?** For one illustrative
cable, a fixed summer ground temperature of 21.3 °C allows 1049 A. The measured
ground would allow 6.3 % more on average, but it is warmer than the fixed value
in 8310 of 87,663 hours. The unknown soil resistivity matters more than either.
This is a teaching result, not a rating method for real installations.

![Potsdam measured and modelled soil temperature](docs/img/soil_temperature.png)

Error against grid spacing for every solver:
[figure](docs/img/convergence.png) and `results/convergence.json`. One entry,
the line-source transient, converges with order 1.88 instead of 2; the reason
is given in [docs/00_basics.md](docs/00_basics.md).

## Install

Python 3.10 or newer is required.

```bash
pip install git+https://github.com/Kursat6155/pde-lab
```

For development, clone the repository and run:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

The raw measurements in `data/raw/` are packaged with the distribution, so
the installed package works outside the repository checkout. Examples write
results to `results/` and figures to `docs/img/`; they never write into the
installed package directory.

## Quickstart

The following snippet runs from any directory after installation:

```python
from pdelab import beams, cable, data, hyperbolic

print(round(cable.bipolar_thermal_resistance(1.0, 0.8, 0.1), 6))
print(round(cable.line_source_thermal_resistance(1.0, 0.8, 0.1), 6))
print(round(float(hyperbolic.bessel_zeros(0, 1)[0]), 6))
print(round(beams.simply_supported_square_plate_deflection(60)["coefficient"], 8))
rows = data.load_sandbox_measurements()
print(len(rows), sum(row["use"] for row in rows))
potsdam = data.load_potsdam_soil_temperature()
print(len(potsdam["time"]), potsdam["missing"][0])
```

The outputs are `0.551433`, `0.551589`, `2.404826`, the plate coefficient
about `0.0040622`, `34 30`, and `122727 11`.

## Features

- Non-uniform tensor grids, per-cell coefficients and harmonic face means in
  the elliptic operator, reused by the parabolic time stepper.
- Sub-cell area fractions for circular heater layers and cable layers.
- Exact reference solutions next to the solvers: manufactured, Fourier
  series, similarity, periodic wave, Bessel zeros, beams, plate, Green
  functions, bipolar cable, exponential integral with image, and the
  Kirchhoff drying transform.
- Real-data workflows: sand box measurements with fits and sensitivities;
  14 years of DWD Potsdam hourly soil temperatures with a continuous
  diffusivity fit on 2015 and an unseen 2016-2025 test.
- Time-dependent cable loading: daily cycle, cyclic rating factor, emergency
  overload from a 75 % preload, and convolution of a single step response.
- Nonlinear steady cable models: temperature-dependent conductor resistance
  with a critical current, and two-zone drying soil with a rating loss.
- Steady rating comparison of measured 100 cm ground temperature against a
  fixed summer ground temperature, with a soil-resistivity sensitivity.
- Sparse direct linear solves, reproducible JSON and CSV outputs, figures
  generated by scripts in `examples/`, and checks against `results/` by
  `tools/check_readme.py`.

## Assumptions and limitations

- **Scope.** This is a numerical teaching laboratory. Lumped thermal
  networks are common in cable-rating practice; this project solves the heat
  equation itself and teaches the mathematics. It is not a rating tool for
  real installations and is not a claim to be the first or the only such
  resource.
- **Buried cable example.** All cable data in the transient and nonlinear
  sections are an **illustrative** single-core XLPE set, not a product or a
  particular installation. Dielectric losses and screen/sheath losses are
  neglected, mutual heating of adjacent cables is neglected, and no cable
  spacing is used. The linear loading section holds the conductor resistance
  at its 20 °C value; the nonlinear section adds the temperature
  coefficient. The exact bipolar formula assumes an isothermal cable
  surface; the high-conductivity disk model tends to it, while the
  uniform-source model tends to ln(2u). Box truncation decays slowly because
  the source and image form a two-dimensional dipole.
- **Sand box boundary.** Holding the sides at ambient temperature reproduces
  the measurements much better than the stated insulated sides, but that
  side boundary was chosen after seeing the insulated case fail. It is a
  diagnostic comparison, not an independent blind prediction. The published
  model values agree with the held-side solution. The production grid uses
  area fractions in cut cells and a 30 mm outer grid; residual sensor grid
  uncertainty is about 0.15 K.
- **Linear model and ambient shift.** Conduction with fixed properties is
  linear, so the rise over ambient cannot depend on the ambient temperature.
  The measurements show a mean shift of 3.70 K (range -0.42 to 6.37 K) over
  13 matched sensors between the two tests, while the published model column
  shows a mean shift of 3.38 K. Moisture and temperature-dependent
  conductivity, three-dimensional end losses and a temperature-dependent
  film coefficient could each contribute; the data do not identify one.
- **Geometry and power uncertainties.** The paper figures show a 1.56 m wide
  box, 0.80 m long heaters with a 0.578 m winding and a 1.06 m axial depth,
  while the stated inputs give a 1.53 m width and 20 W per heater used as
  20 W/m. The paper also states a sand volume of 1.38 m3 and a 1.5 m high
  box, which implies a fill depth of 0.83 m below the surface; what lies
  below that is unknown and the bottom there is only an insulated
  sensitivity. The two-dimensional model cannot represent finite heater
  length; width, implied fill depth and linear power are run as
  sensitivities. Linear power is the largest sensitivity.
- **Potsdam soil data.** The DWD file description gives the timestamp as
  YYYYMMDDHH24 in UTC without settling from the files whether it is the start
  or end of the hour. All depths share one convention, so a common shift
  cancels; shifting only the 5 cm driver tests that the series are aligned
  with each other and leaves the 100 cm MAE unchanged while changing the
  shallow diurnal comparison. The model is driven only by measured 5 cm
  temperature, uses a constant diffusivity, and is slightly warm on the
  unseen years (+0.06 to +0.21 K bias). Seasonal moisture, freezing and
  sensor changes are possible causes that the data do not separate. Missing
  hourly rows are inserted and the 5 cm driver is linearly interpolated over
  short gaps; deeper missing values are ignored. The exponential-running-mean
  baseline fits a time constant, a gain and an offset per depth on 2012-2015,
  nine parameters in total, while the heat equation uses one parameter for all
  depths.
- **Fixed ground temperature.** The comparison of a fixed summer ground
  temperature with the measured 100 cm record is a temperature-only study on
  one illustrative cable with no soil moisture measurement, no drying, no
  thermal history and no losses. The fixed 21.3 °C value is itself taken from
  the same 2016-2025 data, so the comparison is in-sample; the hour-by-hour
  steady ratings ignore the thermal inertia of the cable and its
  surroundings. It is not a rating method for real installations. Soil
  resistivity changes the allowable current much more than the measured
  temperature range does.
- **Data transcription.** Sand box sensor T25 is omitted because no
  coordinates are given. Four 40 °C rows whose measured values appear to be
  repeated from the 3.9 °C rows are kept with `use = no`; one 3.9 °C row
  (T09) is kept but flagged because it is close to another sensor and about
  6 K below its neighbour. Only `use = yes` rows enter the metrics.

## Reading path

Start with the basics, then the three classical equations, then the beam,
plate and Green problems, and finish with the real-data cable studies. Each
page starts from plain words and a hand-worked example and ends with
exercises and short answers.

1. [docs/00_basics.md](docs/00_basics.md) - PDEs in plain words,
   classification, boundary conditions and the convergence table.
2. [docs/01_elliptic.md](docs/01_elliptic.md) - finite-volume Poisson and
   Laplace, harmonic means, radial geometry and exact checks.
3. [docs/02_parabolic.md](docs/02_parabolic.md) - theta schemes, stability
   limit, Crank-Nicolson ringing, erfc and periodic surface solutions.
4. [docs/03_hyperbolic.md](docs/03_hyperbolic.md) - leapfrog, characteristics,
   plucked string, Gibbs overshoot and the circular membrane.
5. [docs/04_beams_plates_green.md](docs/04_beams_plates_green.md) - beams,
   two-Poisson plate, half-plane image and exponential integral.
6. [docs/05_buried_cable.md](docs/05_buried_cable.md) - bipolar external
   resistance, isothermal check, truncation study, sand box cases, fits and
   sensitivities.
7. [docs/06_real_ground.md](docs/06_real_ground.md) - Potsdam soil
   conduction, baselines, annual-wave estimates and the fixed-ground-
   temperature question.
8. [docs/07_loading_in_time.md](docs/07_loading_in_time.md) - transient
   cable line-source check, daily cycle, cyclic rating factor, emergency
   overload and superposition.
9. [docs/08_when_it_becomes_nonlinear.md](docs/08_when_it_becomes_nonlinear.md)
   - conductor resistance runaway, drying soil and the Kirchhoff check.
10. [docs/data.md](docs/data.md) - sources, licences, transcription and use
    flags.
11. [docs/api.md](docs/api.md) - public Python interface.

Prerequisites: secondary-school algebra for the basics and early pages;
matrices and eigenvalues for the later parts of the hyperbolic, beam, plate
and cable pages. Python is used for the reproducible checks, but each page
has a hand-worked example and exercises with short answers.

## Project structure

```text
pde-lab/
├── data/raw/                  # sand box and Potsdam soil measurements
├── docs/                      # teaching pages, API reference and figures
├── examples/                  # scripts that generate results and figures
├── results/                   # generated JSON and CSV outputs
├── src/pdelab/                # package source
├── tests/                     # pytest suite
├── tools/check_readme.py      # checks documented numbers against results
├── CHANGELOG.md
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── MANIFEST.in
├── pyproject.toml
└── setup.py                   # packages raw data into the build
```

## Related projects

- [draw-a-wind-tunnel](https://github.com/Kursat6155/draw-a-wind-tunnel): draw a shape, measure its drag and beat the record; the flow solver is compared with a published benchmark
- [simulations-that-lie](https://github.com/Kursat6155/simulations-that-lie): two simulations, one with wrong physics; a [browser game](https://kursat6155.github.io/simulations-that-lie/) and eight bugs to repair in Python.
- [grid-operator-sim](https://github.com/Kursat6155/grid-operator-sim): frequency, cascades and a year of grid operation, with a [browser game](https://kursat6155.github.io/grid-operator-sim/).
- [power-systems-notebooks](https://github.com/Kursat6155/power-systems-notebooks): load flow, short circuit, economic dispatch and reliability from first principles, in five notebooks.
- [problem-of-the-week](https://github.com/Kursat6155/problem-of-the-week): one short engineering problem every week with a machine-checked answer.

All projects by topic: [topic explorer](https://kursat6155.github.io/strategos-portfolio/).

## Related simulations

- [Heat Equation](https://eigenarium.com/en/sim/heat-equation/): heat flow on a plate.
- [Standing Waves](https://eigenarium.com/en/sim/standing-waves/): vibration modes of strings and plates.

[Eigenarium](https://eigenarium.com/en/) is my free, open collection of interactive science simulations.

## Contributing

Contributions are welcome; please read `CONTRIBUTING.md` and open an issue
before a large change. Run `ruff check .`, `pytest -q` and
`python tools/check_readme.py` before opening a pull request.

## Citation

If you use this software, cite it as below or use `CITATION.cff`:

```bibtex
@software{deniz_pde_lab_2026,
  author  = {Deniz, Kürşat},
  title   = {pde-lab},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/Kursat6155/pde-lab}
}
```

## Author

**Kürşat Deniz** - [GitHub](https://github.com/Kursat6155) -
[website](https://kursatdeniz.me)
