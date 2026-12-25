# Basics: partial differential equations in plain words

This page is for a reader with basic Python and secondary-school algebra.
No previous course on partial differential equations is assumed. After
reading it you should be able to say what a partial differential equation
(PDE) describes, name the three classical types, explain the three common
boundary conditions, and read a convergence table.

The reading path is:

1. `00_basics.md` (this page): ideas, classification, units and worked examples.
2. `01_elliptic.md`: steady conduction by finite volumes and exact checks.
3. `02_parabolic.md`: heat equation, theta schemes, stability and ringing.
4. `03_hyperbolic.md`: waves, strings, Gibbs overshoot and a circular membrane.
5. `04_beams_plates_green.md`: beams, plates and Green functions.
6. `05_buried_cable.md`: the buried cable and the sand box measurements.
7. `data.md`: source, transcription and data limitations.
8. `api.md`: public Python interface.

Prerequisites: secondary-school algebra and simple derivatives for this
page and the beginner parts of `01` to `03`; matrices and eigenvalues for
the later parts of `03`, `04` and `05`. Python is used for the reproducible
checks, but every main idea is shown by hand first.

## What a PDE is

A differential equation relates a quantity to its rates of change. An
ordinary differential equation has one independent variable. A partial
differential equation has two or more, for example position $x$, position
$y$, and time $t$. A solution is a function that satisfies the equation
everywhere in a region and also fits the stated conditions on the edge of
that region and, for time-dependent problems, at the starting time.

In this project the unknown $T(x,y,t)$ is often a temperature in degrees
Celsius or kelvin, but the same mathematics describes a string displacement
$u(x,t)$ or a plate deflection $w(x,y)$. The equations and units are:

- **Heat equation** (parabolic): $\partial T/\partial t = \alpha (T_{xx}+T_{yy}) + s$.
  Here $\alpha = k/(\rho c)$ is thermal diffusivity in $\mathrm{m^2/s}$, $k$
  is conductivity in $\mathrm{W/(m\ K)}$, $\rho$ is density, $c$ is specific
  heat capacity and $s$ is a source per unit heat capacity.
- **Laplace or Poisson equation** (elliptic): $-(k T_x)_x - (k T_y)_y = q$.
  It describes a steady balance with no time derivative. $q$ is heat
  generation per unit volume in $\mathrm{W/m^3}$.
- **Wave equation** (hyperbolic): $u_{tt} = c^2 u_{xx}$. The wave speed $c$
  has units of $\mathrm{m/s}$.
- **Biharmonic equation** (elliptic, fourth order): $D \nabla^4 w = q$ for a
  plate with flexural rigidity $D$ in $\mathrm{N\ m}$.

## Classification in one sentence each

The classification comes from the highest-order derivatives.

- **Elliptic** equations describe equilibrium. Information at any point is
  influenced by the whole boundary, and a small local change spreads
  everywhere. Steady conduction, Laplace's equation and the biharmonic plate
  equation are elliptic.
- **Parabolic** equations describe diffusion in time. A sharp initial
  feature spreads and smooths; high spatial frequencies decay faster than
  low ones. The heat equation is parabolic.
- **Hyperbolic** equations describe propagation with finite speed. A
  disturbance travels along characteristics and does not instantly smooth
  the whole domain. The wave equation is hyperbolic.

The same physical material can produce an elliptic equation when steady and
a parabolic equation when changing in time. That is the central lesson of the
buried cable page: the equation is the same, but the boundary condition
changes the temperature by about $40$ K.

## Boundary conditions

On each side of a region one condition is needed for a second-order elliptic
or parabolic equation:

- **Dirichlet**: the value is fixed, for example $T = T_{\mathrm{amb}}$ on a
  side held at ambient temperature.
- **Neumann**: the outward heat flux is fixed, for example zero flux on an
  insulated side. With $n$ the outward normal, the condition is
  $-k \partial T/\partial n = q_{\mathrm{out}}$.
- **Robin**: a film transfers heat proportional to the temperature
  difference, $-k \partial T/\partial n = h(T - T_{\mathrm{amb}})$, with
  heat-transfer coefficient $h$ in $\mathrm{W/(m^2\ K)}$.

A common mistake is to use zero flux on every side and then wonder why the
temperature rises without limit. Conservation demands that the generated heat
must leave somewhere. An energy balance is the quickest check.

## Worked example: why insulated sides overheat the sand box

Three heaters each release $20$ W per metre of heater length, so the total is
$60$ W/m into a two-dimensional cross-section. The box is $1.53$ m wide and
the top surface transfers heat with $h = 10$ $\mathrm{W/(m^2\ K)}$. If the
sides and bottom are insulated, all $60$ W/m must leave through the top.

The average flux density through the top is

$$
q'' = \frac{60}{1.53} = 39.22\ \mathrm{W/m^2}.
$$

The mean surface temperature rise over ambient is therefore

$$
\Delta T_{\mathrm{surface}} = \frac{q''}{h}
= \frac{39.22}{10} = 3.92\ \mathrm{K}.
$$

Most of the temperature rise is inside the sand. With a simple one-dimensional
estimate through $0.6$ m of sand with $k = 0.3$ $\mathrm{W/(m\ K)}$,

$$
\Delta T_{\mathrm{sand}} = \frac{q'' d}{k}
= \frac{39.22 \times 0.6}{0.3} = 78.4\ \mathrm{K}.
$$

The rough total rise from the heater region to ambient is about $82$ K, far
above the measured rises of roughly $20$ to $50$ K. In the full model the
temperatures near the heaters are around $40$ K too high when the sides and
bottom are insulated; holding the sides at ambient gives a much better match.
That comparison is worked through in `05_buried_cable.md`.

## How the numerics work

The code uses finite volumes on a tensor grid. A cell has a centre, a volume
and faces with an area. The balance of heat in a cell is

$$
\text{outward flux through all faces} = \text{generation in the cell}.
$$

Across a face between two cells the conductivity is the distance-weighted
harmonic mean. The harmonic mean is the right choice because two materials in
series have a total resistance equal to the sum of their resistances; the
conductivity of the lower-conductivity material controls most of the flux.
Dirichlet and Robin sides add a boundary conductance to the diagonal of the
linear system and a known contribution to the right-hand side. Neumann sides
add their flux directly to the right-hand side.

This produces a sparse linear system. Time-dependent problems add a diagonal
mass matrix and step forward with the theta scheme. Sparse direct solvers
keep the examples fast.

## Convergence checks

An exact solution lets us measure error as the grid is refined. If the error
falls like $h^p$ when the spacing $h$ is halved, the observed order is
approximately $\log_2(e_{\mathrm{coarse}}/e_{\mathrm{fine}})$. A least-squares
line through $\log e$ against $\log h$ is used here, which is less sensitive
to one unusual grid than a single ratio. The figure below and the table from
`results/convergence.json` summarise every solver.

![Convergence of every solver against grid spacing](img/convergence.png)

<!-- table:convergence -->

| Solver | Expected order | Observed order | Finest h | Finest error | Below expected |
| --- | --- | --- | --- | --- | --- |
| elliptic manufactured variable k | 2.0 | 2.00 | 0.0125 | 1.12e-04 | no |
| elliptic laplace rectangle fourier | 2.0 | 1.97 | 0.003125 | 1.19e-05 | no |
| elliptic radial annulus poisson | 2.0 | 2.00 | 0.005 | 3.13e-06 | no |
| parabolic 1d mode crank nicolson | 2.0 | 2.00 | 0.00625 | 4.53e-06 | no |
| parabolic 2d mode crank nicolson | 2.0 | 1.96 | 0.03125 | 2.12e-04 | no |
| parabolic erfc similarity | 2.0 | 2.00 | 0.0125 | 2.27e-05 | no |
| parabolic periodic surface | 2.0 | 2.00 | 0.05208 | 7.21e-04 | no |
| hyperbolic leapfrog wave | 2.0 | 2.00 | 0.003125 | 3.48e-04 | no |
| membrane radial eigenvalue | 2.0 | 2.00 | 0.0025 | 2.37e-06 | no |
| beam clamped free root | 2.0 | 2.01 | 0.003125 | 7.63e-06 | no |
| plate two poisson solves | 2.0 | 2.08 | 0.00625 | 1.53e-08 | no |
| green point half plane | 2.0 | 2.05 | 0.004167 | 9.20e-06 | no |
| green line source exponential integral | 2.0 | 1.88 | 0.003125 | 3.06e-06 | yes |
| cable field point source | 2.0 | 2.10 | 0.01 | 5.28e-05 | no |
| sandbox grid refinement | no order | no clean order | 0.0015 | 1.49e-01 K | no |
| soil half space erfc | 2.0 | 1.97 | 0.005 | 4.71e-05 | no |
| cable layered steady resistance | no order | no clean order | 0.002 | 1.56e-03 K m/W | no |
| runaway conductor resistance pde | no order | no clean order | 0.002 | 1.03e-01 K | no |

An entry counts as below its expected order only when the least-squares
order is more than a tolerance of $0.1$ below expectation. With that rule
the rectangle Fourier check ($1.97$) and the two-dimensional heat mode
($1.96$) are second order and are not flagged. One entry remains below its
expected order and carries a reason in `results/convergence.json`.

- The line-source heat equation converges at order $1.88$ instead of $2.00$.
  The point source is regularised in the innermost radial cell and the
  cell-centred radial operator has a weak pre-asymptotic term near $r=0$.
  The error keeps falling and the slope approaches two on finer grids.
- The sand box, layered cable and runaway conductor entries have an
  irregular error sequence because cut-cell curved interfaces, the layered
  geometry and the nonlinear source change which cells are cut as the grid
  changes. No order is fitted for them: their plotted error is the
  difference to the finest grid, labelled "difference to the finest grid,
  no clean order". Their remaining uncertainty at the finest grid is
  $0.149$ K for the sand box (production grid against the $h = 1.5$ mm
  reference), $1.56\times 10^{-3}$ K m/W for the layered cable resistance
  and $0.103$ K for the runaway conductor temperature.
- New solvers have their own entries: the one-dimensional soil heat solver
  reaches the expected second order on the erfc check, while the layered
  cable resistance and the nonlinear conductor resistance PDE are listed
  with their remaining grid uncertainty instead of a fitted order.

## Units quick check

A useful habit is to carry units:

- $k$ in $\mathrm{W/(m\ K)}$ times $\partial T/\partial x$ in $\mathrm{K/m}$
  gives $\mathrm{W/m^2}$, a heat flux density.
- $q$ in $\mathrm{W/m^3}$ times a volume in $\mathrm{m^3}$ gives watts.
- In a two-dimensional cross-section with unit depth, a source in
  $\mathrm{W/m}$ divided by area in $\mathrm{m^2}$ is a volumetric rate in
  $\mathrm{W/m^3}$; the solver consistently multiplies by cell area.

## Exercises

1. Classify $u_t = k u_{xx}$, $u_{xx} + u_{yy} = 0$ and
   $u_{tt} = c^2 u_{xx}$ as elliptic, parabolic or hyperbolic.
2. A box is $2$ m wide, the total heat input is $30$ W/m and the top film
   coefficient is $10$ $\mathrm{W/(m^2\ K)}$. What is the mean top flux
   density and the mean surface temperature rise?
3. Repeat the hand energy balance for the $1.53$ m wide sand box with
   $60$ W/m, $k = 0.3$ $\mathrm{W/(m\ K)}$, cover $0.6$ m and
   $h = 10$ $\mathrm{W/(m^2\ K)}$. What total rise does the one-dimensional
   estimate give?
4. Name the boundary condition type: (a) a side held at $20$ °C, (b) an
   insulated side, (c) a film with $h(T - T_{\mathrm{amb}})$.
5. Two errors are $4.0\times 10^{-3}$ and $1.0\times 10^{-3}$ when the grid
   spacing is halved. What is the observed order?

<details>
<summary>Short answers</summary>

1. Heat equation parabolic; Laplace equation elliptic; wave equation
   hyperbolic.
2. $q'' = 30/2 = 15$ $\mathrm{W/m^2}$; surface rise $15/10 = 1.5$ K.
3. $q'' = 60/1.53 = 39.22$ $\mathrm{W/m^2}$; surface rise $3.92$ K; sand
   drop $78.4$ K; total about $82.3$ K.
4. (a) Dirichlet, (b) Neumann with zero outward flux, (c) Robin.
5. $p = \log_2(4.0) = 2$.

</details>
