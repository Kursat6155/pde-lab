# Steady conduction: finite volumes for Poisson and Laplace

This page starts with steady heat conduction in a material, turns it into a
finite-volume linear system, and checks the implementation against exact
solutions. The module is `pdelab.elliptic`. Prerequisites are the basics page,
ordinary derivatives and simple linear algebra. For the radial part, the
logarithm rule is enough.

## The idea in plain words

At steady state there is no heat storage. Every small cell of material must
send out exactly as much heat as it generates inside, plus any heat it
receives from its neighbours. If a cell has higher temperature than its
neighbour, heat flows from the hot cell to the cold cell. The rate is set by
the conductivity and by the distance and area between the cell centres.

Write the balance for a Cartesian cell:

$$
\int_{\mathrm{cell}} \nabla \cdot (k \nabla T)\ dA + \int_{\mathrm{cell}} q\ dA = 0.
$$

In two dimensions with unit depth, the integral of
$\nabla \cdot (k \nabla T)$ over the cell is the net **inward** heat flow
through its faces (the outward heat flux is $-k \nabla T$). The balance says
that net inward heat flow plus generation is zero. This is the finite-volume
method: it conserves energy cell by cell, and it handles a variable
conductivity naturally.

## A small hand calculation

Take a one-dimensional rod of length $1$ with $k = 1$, source $q = 1$,
and $T = 0$ at both ends. The exact solution is

$$
T(x) = \frac{x(1-x)}{2}, \qquad \max T = 0.125 \text{ at } x = 0.5.
$$

Put four equal cells with centres $x = 0.125, 0.375, 0.625, 0.875$ and
spacing $h = 0.25$. The face conductance between two cells is
$g = k/h = 4$. A Dirichlet face at distance $h/2$ has conductance
$2k/h = 8$. The first cell equation is

$$
8(T_1 - 0) + 4(T_1 - T_2) = h q = 0.25,
$$

and the middle cell has

$$
4(2T_2 - T_1 - T_3) = 0.25.
$$

By symmetry $T_4 = T_1$ and $T_3 = T_2$. Dividing the first equation by
four gives $3T_1 - T_2 = 0.0625$, and the second equation with $T_3 = T_2$
gives $T_1 - T_2 = -0.0625$, so $T_2 = T_1 + 0.0625$. Substitution into the
first then gives $2T_1 = 0.125$, hence

$$
T_1 = 0.0625, \qquad T_2 = 0.125.
$$

The exact values at those cell centres $x = 0.125$ and $x = 0.375$ are
$0.0547$ and $0.1172$; refining the grid brings the numerical values to the
exact profile at second order. The right-hand side is volumetric source
times cell volume, never source times cell centre alone.

## Variable conductivity and harmonic face means

When cell $i$ has conductivity $k_i$ and cell $i+1$ has $k_{i+1}$, the
resistance between their centres is the sum of two half-cell resistances:

$$
R_{i,i+1/2} = \frac{d_i}{k_i} + \frac{d_{i+1}}{k_{i+1}},
$$

where $d_i$ is the distance from the cell centre to the shared face. The face
conductance is $1/R_{i,i+1/2}$ times the face area. Equivalently, the face
conductivity is the distance-weighted harmonic mean

$$
k_{i+1/2} = \frac{d_i + d_{i+1}}{d_i/k_i + d_{i+1}/k_{i+1}}.
$$

For equal distances this is $2 k_i k_{i+1}/(k_i + k_{i+1})$. The harmonic mean
is used because layers in series add resistance; the lower conductivity
controls the flux. An arithmetic mean would over-predict the flux across a
sharp material contrast.

The solver stores one conductivity per cell and evaluates the face mean in
the assembly. Conductivity and source can be scalars, arrays of shape
`(nx, ny)`, or callables of position. The grid may be non-uniform in each
direction, so small cells can be placed around a heater or a sensor without
refining the whole domain.

## Boundary conditions on each side

Our outward flux convention is $q_{\mathrm{out}} = -k \partial T/\partial n$.
For a boundary face at distance $d/2$ from the cell centre:

- **Dirichlet** $T = T_b$: add conductance $k A/(d/2)$ to the diagonal and
  $k A/(d/2) T_b$ to the right-hand side.
- **Neumann** outward flux $q_{\mathrm{out}}$: add $-q_{\mathrm{out}} A$ to
  the right-hand side. Zero flux adds nothing.
- **Robin** film $q_{\mathrm{out}} = h(T_b - T_{\mathrm{amb}})$: eliminate
  $T_b$ between the film and the half-cell conduction to get
  $q_{\mathrm{out}} = G (T_{\mathrm{cell}} - T_{\mathrm{amb}})$ with

  $$
  G = \frac{A}{d/(2k) + 1/h}.
  $$

  Add $G$ to the diagonal and $G T_{\mathrm{amb}}$ to the right-hand side.

## One-dimensional radial geometry

For a cylinder the steady radial equation is

$$
\frac{1}{r}\frac{d}{dr}\left(r k \frac{dT}{dr}\right) + q = 0.
$$

Between radii $r_1$ and $r_2$ the exact thermal resistance per unit length is
$\ln(r_2/r_1)/(2\pi k)$. Using this logarithmic resistance instead of a
straight-line distance makes the discrete radial operator exact for the
logarithmic profile and keeps it second order for a general source. The
outer boundary can be Dirichlet, Neumann or Robin exactly as in Cartesian
geometry. The same module also supports spherical geometry.

## Worked example: logarithmic temperature in an annulus

Consider a cylinder with inner radius $0.1$ m at $T = 0$, outer radius
$0.2$ m at $T = 10$ K and no source. The steady solution is

$$
T(r) = 10 \frac{\ln(r/0.1)}{\ln 2}.
$$

At $r = 0.15$ m this gives $10 \times \ln(1.5)/\ln 2 = 5.85$ K. A
finite-volume solver with logarithmic face resistances reproduces this
profile to round-off on any radial mesh because the log solution is exactly
linear in $\ln r$. If a uniform source is present, the solution is
quadratic plus a logarithm; the grid error then falls at second order.

## Exact checks

The single-cell balance is too simple to reveal a programming mistake, so
the module is checked against known solutions:

1. **Manufactured variable-conductivity solution.** Choose
   $T = \sin(\pi x)\sin(\pi y)$ and a smooth $k$, or the exponential form
   used in the examples. Compute the source analytically from
   $q = -\nabla \cdot (k \nabla T)$, apply the exact boundary values and
   compare. Because both the exact solution and the discrete operator are
   second order, the error falls like $h^2$.
2. **Laplace on a rectangle by Fourier series.** With zero conditions on
   three sides and $T = \sin(\pi x/a)$ on the top, the exact solution is

   $$
   T(x,y) = \sin\left(\frac{\pi x}{a}\right)
   \frac{\sinh(\pi y/a)}{\sinh(\pi b/a)}.
   $$

   A constant top value is the classical infinite odd Fourier series

   $$
   T = \frac{4}{\pi}\sum_{n\ \mathrm{odd}}
   \frac{1}{n}\sin\left(\frac{n\pi x}{a}\right)
   \frac{\sinh(n\pi y/a)}{\sinh(n\pi b/a)}.
   $$

   The code evaluates the ratio with exponentials to avoid overflow. The
   numerical check compares the solver and the series at four off-centre
   points on a non-square $1.2 \times 0.8$ rectangle, avoiding the square
   centre where symmetry alone fixes the answer at $1/4$.
3. **Poisson equation on a disc.** For $-k \nabla^2 T = q$ with $T = 0$ at
   radius $R$, the radial solution is
   $T(r) = q(R^2-r^2)/(4k)$. This checks the radial operator including the
   centre cell.
4. **Poisson integral formula on the disc.** A harmonic function inside a
   disc is found from its boundary values $f(\phi)$ by

   $$
   T(r,\theta) = \frac{1}{2\pi}\int_0^{2\pi}
   \frac{R^2-r^2}{R^2-2Rr\cos(\theta-\phi)+r^2} f(\phi)\ d\phi.
   $$

   For $f(\phi) = 1 + 0.5\cos\phi + 0.25\sin(2\phi)$ the integral is exact
   for the polynomial harmonic function
   $1 + 0.5 r \cos\theta/R + 0.25 (r/R)^2 \sin 2\theta$. The code evaluates
   the integral by the midpoint rule, which is spectrally accurate for a
   smooth periodic integrand.

<!-- table:elliptic_checks -->

| Check | Cells / terms | Error |
| --- | --- | --- |
| Manufactured variable conductivity | 40 x 40 | 4.49e-04 |
| Laplace sine mode on rectangle | 80 x 80 | 1.86e-04 |
| Constant-top Fourier series vs off-centre points (1.2 x 0.8) | 999 terms / 48 x 32 | 1.89e-04 |
| Poisson equation on disc | 80 radial cells | 5.32e-05 |
| Poisson integral formula on disc | 1024 points | 2.22e-16 |

The manufactured solution is discussed further in the convergence study:
its observed order is $2.00$. The rectangle sine mode gives $1.97$ on the
coarse grids and is within the $0.1$ order tolerance of second order; it is
not marked below expected. The complete table for all solvers is in
`00_basics.md` and `results/convergence.json`.

## Exercises

1. What is the harmonic mean of $k = 1$ and $k = 4$ for two equal-width
   cells?
2. For $-T'' = 1$ on $0 \lt x \lt 1$ with $T(0) = T(1) = 0$, where is the
   maximum and what is its value?
3. In an annulus with inner radius $0.1$ m at $0$ K and outer radius $0.2$ m
   at $10$ K, what is the temperature at $r = 0.15$ m?
4. For $T(x,y) = \sin(\pi x)\sin(\pi y)$ with $k = 1$, what source $q$
   satisfies $-\nabla^2 T = q$ at $(0.5,0.5)$?
5. Why is a harmonic mean used at a face between two materials instead of an
   arithmetic mean?

<details>
<summary>Short answers</summary>

1. $2\times 1\times 4/(1+4) = 1.6$.
2. At $x = 0.5$, with $T = x(1-x)/2 = 0.125$.
3. $10\ln(1.5)/\ln 2 = 5.85$ K.
4. $2\pi^2 \sin(\pi/2)\sin(\pi/2) = 2\pi^2 = 19.74$.
5. Resistances in series add, so the layer with lower conductivity limits
   the flux; the harmonic mean is the equivalent conductivity of two series
   layers.

</details>
