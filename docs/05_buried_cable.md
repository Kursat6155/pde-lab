# The buried cable and the sand box experiment

This page applies the steady heat equation to two practical questions: the
external thermal resistance of a single buried cable, and the temperature
field around three electric heaters in a sand box compared with published
measurements. The module is `pdelab.cable`; the measurements are loaded by
`pdelab.data`.

The lesson in one line: the same conduction equation with insulated sides
and bottom predicts temperatures about $40$ K too high; holding the sides at
ambient temperature removes almost all of that error. The boundary condition,
not the equation, makes the difference.

## External thermal resistance of one buried cable

Consider an isothermal circular cable of outer diameter $D_e$ buried with
its axis at depth $L$ below a ground surface held at ambient temperature.
The exact external thermal resistance per unit length follows from bipolar
coordinates:

$$
T_4 = \frac{\rho}{2\pi}
\ln\left(u + \sqrt{u^2 - 1}\right),
\qquad u = \frac{2L}{D_e}.
$$

Here $\rho = 1/k$ is soil thermal resistivity in $\mathrm{K\ m/W}$ and $T_4$
has units $\mathrm{K\ m/W}$ because it multiplies the linear power in W/m
to give a temperature rise in K. This is the same geometry used in cable
rating standards such as IEC 60287-2-1, but the numerical model here solves
the heat equation directly.

For a deep cable $u \gg 1$ and the logarithm is close to
$\ln(2u) = \ln(4L/D_e)$. The approximation

$$
T_4 \approx \frac{\rho}{2\pi}\ln(2u)
$$

is the potential of a line source plus a negative image at the mirror depth
below the surface. The difference between the exact and approximate
expressions is of order $(D_e/(4L))^2$ and is small for a deeply buried
cable. The exact formula assumes an **isothermal cable surface**; the
uniform-source grid model used for the usual numerical resistance is a
different limit and approaches the line-source approximation instead.

### Numerical solution and box truncation

The code solves the two-dimensional steady equation on a stretched
Cartesian grid. The ground surface and the outer sides of a rectangular box
are held at zero temperature, and heat is introduced uniformly in a small
region inside the cable radius. The mean temperature on the circle of radius
$D_e/2$ is divided by unit linear power. Using an illustrative soil
resistivity of $1.0$ $\mathrm{K\ m/W}$, depth $0.8$ m and diameter $0.1$ m
gives the following comparison. These values are an illustrative example,
not a rating of a particular cable.

<!-- table:cable_resistance -->

| Model | Resistance (K m/W) | Difference from exact (K m/W) | Difference from exact (%) |
| --- | --- | --- | --- |
| Exact bipolar | 0.551433 | +0.000000 | +0.000% |
| Line-source approximation ln(2u) | 0.551589 | +0.000156 | +0.028% |
| Numerical grid solution | 0.551810 | +0.000377 | +0.068% |

The numerical scheme uses an uneven grid that is fine near the cable and
geometrically stretched towards the outer box, with sparse direct solves.
The reference solve used $h = 2.5$ mm near the cable with a box $102.4$ m
wide and $51.2$ m deep. The uniform-source numerical result is within
$0.07$ % of the exact bipolar value and within $0.04$ % of the line-source
approximation.

To test the isothermal-surface formula directly, the cable disk can be
given a very high conductivity (the metal-sheath limit, here
$10^6$ $\mathrm{W/(m\ K)}$) and the source spread over the disk. Grid
refinement then moves its resistance toward the exact bipolar value, while
the uniform-source model stays close to $\ln(2u)$. A shallower case with
$u = 3$ separates the two formulas clearly: the exact value is $0.280550$
$\mathrm{K\ m/W}$ and $\ln(2u)$ gives $0.285167$ $\mathrm{K\ m/W}$, a
difference of $1.65$ %. The high-conductivity result at $h = 1.25$ mm is
$0.277804$ $\mathrm{K\ m/W}$ and falls toward $0.280550$ as the grid is
refined, whereas the uniform-source result is $0.284963$ $\mathrm{K\ m/W}$.

<!-- table:isothermal_check -->

| Case | h (m) | High-k (K m/W) | Uniform source (K m/W) | Exact | ln(2u) |
| --- | --- | --- | --- | --- | --- |
| Deep, u = 16 | 0.01 | 0.533587 | 0.551623 | 0.551433 | 0.551589 |
| Deep, u = 16 | 0.005 | 0.542179 | 0.551658 | 0.551433 | 0.551589 |
| Deep, u = 16 | 0.0025 | 0.546883 | 0.551610 | 0.551433 | 0.551589 |
| Deep, u = 16 | 0.00125 | 0.549005 | 0.551597 | 0.551433 | 0.551589 |
| Shallow, u = 3 | 0.01 | 0.261268 | 0.284920 | 0.280550 | 0.285167 |
| Shallow, u = 3 | 0.005 | 0.270587 | 0.284996 | 0.280550 | 0.285167 |
| Shallow, u = 3 | 0.0025 | 0.275565 | 0.284967 | 0.280550 | 0.285167 |
| Shallow, u = 3 | 0.00125 | 0.277804 | 0.284963 | 0.280550 | 0.285167 |

The question "how wide and deep must the box be?" is important because a
two-dimensional source and its image form a dipole whose potential decays
only as $1/r$ at large distance, not exponentially. A box that looks large
compared with the cable diameter can still be too small. The table below
uses a coarser grid ($h = 10$ mm) and compares each box with the resistance
of a much larger box at the same grid; the width study varies the width
while holding the depth at $32L$, and the depth study varies the bottom depth
while holding the width at $64L$.

<!-- table:cable_truncation -->

| Study | Factor | Box width (m) | Box depth (m) | Resistance (K m/W) | Error vs large box (K m/W) |
| --- | --- | --- | --- | --- | --- |
| Width | 2 | 1.6 | 25.6 | 0.466131 | -8.57e-02 |
| Width | 4 | 3.2 | 25.6 | 0.523137 | -2.87e-02 |
| Width | 8 | 6.4 | 25.6 | 0.543976 | -7.85e-03 |
| Width | 16 | 12.8 | 25.6 | 0.549859 | -1.96e-03 |
| Width | 32 | 25.6 | 25.6 | 0.551356 | -4.68e-04 |
| Width | 64 | 51.2 | 25.6 | 0.551623 | -2.01e-04 |
| Depth | 1.5 | 51.2 | 1.2 | 0.411181 | -1.41e-01 |
| Depth | 2 | 51.2 | 1.6 | 0.479932 | -7.19e-02 |
| Depth | 3 | 51.2 | 2.4 | 0.521619 | -3.02e-02 |
| Depth | 5 | 51.2 | 4.0 | 0.541262 | -1.06e-02 |
| Depth | 10 | 51.2 | 8.0 | 0.549260 | -2.56e-03 |
| Depth | 20 | 51.2 | 16.0 | 0.551234 | -5.90e-04 |
| Depth | 40 | 51.2 | 32.0 | 0.551701 | -1.23e-04 |

A box only a few cable depths wide is still several percent in error. For
one percent accuracy the half-width needs to be around $10$ to $15$ cable
depths and the bottom below the cable around $10$ depths. The slow decay is
a property of the two-dimensional dipole, not a coding fault.

![Temperature field around a buried cable](img/cable_field.png)

The field figure is plotted on a smaller box for visibility; the resistance
values use the much larger boxes in the table.

## The sand box experiment

The data file contains steady thermocouple readings from a laboratory sand
box with three electrical heaters. The stated inputs are: a domain $1.53$ m
wide with $x$ from the left and $y$ from the bottom, heaters at $x = 0.45$,
$0.75$ and $1.05$ m and $y = 0.90$ m, sand surface at $y = 1.50$ m (so the
cover is $0.6$ m), heater outer radius $45$ mm, aluminium core area
$3.8\times 10^{-4}$ $\mathrm{m^2}$ with $k = 200$ $\mathrm{W/(m\ K)}$,
granular glass $k = 0.17$ $\mathrm{W/(m\ K)}$, sand
$k = 0.3$ $\mathrm{W/(m\ K)}$, $20$ W per heater (used in the paper as
$20$ W per metre), surface film coefficient
$10$ $\mathrm{W/(m^2\ K)}$, ambients $40$ °C and $3.9$ °C, and sides and
bottom stated as zero flux. The stated measurement uncertainties are
$0.5$ K, $1$ mm and $0.5$ W. The paper also states a sand volume of
$1.38$ $\mathrm{m^3}$ and a box $1.5$ m high, while its figures show a
$1.56$ m wide box and a $1.06$ m axial depth; the implied fill height is
$1.38/(1.56\times 1.06) = 0.83$ m below the surface, and the material below
that depth is unknown.

The finite-volume model uses a stretched grid with $h = 3$ mm in the heater
and sensor region and a $30$ mm outer grid. Circular heater layers are
represented by sub-cell area fractions in cut cells for both conductivity
and source; the source is distributed in proportion to the aluminium core
fraction. The production grid has $52{,}595$ cells. A cut-cell curved
interface is expected to converge at first order, not second order; the
remaining grid uncertainty of the sensor temperatures is $0.18$ K for the
insulated boundary and $0.15$ K for the held-side boundary, measured as the
maximum difference against a finer $1.5$ mm/$15$ mm grid.

The model is linear: if the ambient changes from $40$ °C to $3.9$ °C, every
temperature shifts by the same amount and the rise over ambient is
unchanged. This is a prediction of the model, not an assumption about the
measurements.

### Case 1: sides and bottom insulated, as stated

With zero flux on the sides and bottom, all $60$ W/m must leave through the
top. The hand energy balance gives $q'' = 60/1.53 = 39.22$
$\mathrm{W/m^2}$ and a mean surface rise of $39.22/10 = 3.92$ K. Through
$0.6$ m of sand the one-dimensional estimate is $78$ K more, so the interior
is very hot. With these inputs heat can only leave through the top, which
gives temperatures near the heaters up to about $163$ °C at the $40$ °C
ambient, while the measured values are around $60$ to $90$ °C. The mean
absolute error is $40.31$ K at $40$ °C, with a residual grid uncertainty of
$0.18$ K. The stated inputs do not reproduce the published values; a
boundary with heat removal at the sides is needed.

### Case 2: sides held at ambient temperature, bottom insulated

Holding the left and right sides at ambient temperature and keeping the
bottom insulated gives cold side walls that carry most of the heat away.
There is no fitted parameter in this case. This boundary was chosen after
seeing that case 1 fails, and the published model values agree with it. The
mean error against the measurements drops to 1.62 K at 40 °C and
3.10 K at 3.9 °C, with residual grid uncertainties of 0.15 K at both
ambients. Against the published model column, the mean absolute difference
is $1.52$ K at $40$ °C and $2.67$ K at $3.9$ °C.

![Sand box temperature maps and measured against modelled temperatures](img/sandbox_temperature.png)

<!-- table:sandbox_cases -->

| Case | Ambient (°C) | Rows | MAE (K) | Bias (K) | Max abs (K) |
| --- | --- | --- | --- | --- | --- |
| Insulated sides and bottom | 40 | 13 | 40.31 | 40.31 | 51.08 |
| Insulated sides and bottom | 3.9 | 17 | 37.98 | 37.98 | 46.66 |
| Sides held at ambient | 40 | 13 | 1.62 | 1.15 | 4.10 |
| Sides held at ambient | 3.9 | 17 | 3.10 | -2.77 | 6.34 |
| Wall coefficient fitted on 40 °C | 40 | 13 | 1.62 | 1.16 | 4.10 |
| Wall coefficient fitted on 40 °C | 3.9 | 17 | 3.10 | -2.77 | 6.34 |
| Sand conductivity fitted on 40 °C | 40 | 13 | 1.04 | -0.23 | 3.40 |
| Sand conductivity fitted on 40 °C | 3.9 | 17 | 4.29 | -4.22 | 7.37 |
| Published model column | 40 | 13 | 0.76 | -0.36 | 2.41 |
| Published model column | 3.9 | 17 | 0.73 | -0.50 | 2.86 |

The metrics use only rows with `use = yes`; error is model minus measured,
bias is the mean error and max abs is the largest absolute error. The
published model column is tested against the same measured rows for
reference. The published values have smaller scatter than the held-side
model, especially at $3.9$ °C, and the reason is not resolved by these
measurements alone.

### Case 3: one parameter fitted on the 40 °C test, 3.9 °C held out

Two separate one-parameter fits are tried, always using only the $40$ °C
rows.

- Replace the held side temperature by a Robin side wall with a heat-transfer
  coefficient $h_w$. Fitting $h_w$ on the $40$ °C data sends it to the upper
  search bound $10^4$ $\mathrm{W/(m^2\ K)}$ (the numerical value is $9782$),
  which is effectively the held-side limit of case 2. The data prefer the
  held sides over any finite wall resistance on this grid.
- Keep the sides held at ambient and fit the sand conductivity on the
  $40$ °C data. The best value is $k = 0.3128$ $\mathrm{W/(m\ K)}$ instead
  of the stated $0.3$. This improves the $40$ °C MAE to $1.04$ K, but
  predicting the $3.9$ °C test with the same value worsens the MAE to
  $4.29$ K with a bias of $-4.22$ K. The fit does not transfer to the other
  ambient.

<!-- table:fit_parameters -->

| Fit | Value | Unit | Note |
| --- | --- | --- | --- |
| Side wall h_w, fitted on 40 °C | 9782 | W/(m2 K) | at upper search bound 1e4; effectively held sides |
| Sand conductivity k, fitted on 40 °C | 0.3128 | W/(m K) | sides held at ambient; 3.9 °C held out |

### Why the two tests differ: a linear model cannot do this

In any linear conduction model with fixed properties, the temperature rise
over ambient is independent of the absolute ambient temperature. If a model
with sides held at ambient gives a rise of $R$ by superposition, changing the
ambient by $-36.1$ K changes every predicted temperature by exactly
$-36.1$ K. Our case 2 temperatures obey this to round-off, so its rise
difference is exactly zero.

The measurements do not. For the 13 sensors that appear at both ambients,
the measured rise at $3.9$ °C minus the rise at $40$ °C has mean $3.70$ K
and ranges from $-0.42$ K to $6.37$ K; most pairs lie roughly between $2$
and $6$ K. The published model column has a similar mean difference of
$3.38$ K and range $-0.80$ K to $6.12$ K. The flagged sensor T09 at
$3.9$ °C, whose reading appears to repeat the T08 value and is about $6$ K
below its neighbour T15, contributes the negative end of the measured
range. Without it the range is $2.10$ to $6.37$ K.

The following effects could each produce an ambient-dependent rise; the
data here do not identify which one dominates. Moisture content can make
sand conductivity depend on temperature and water migration, and the
conductivity was measured at one condition. The heater construction is
three-dimensional: the active winding is shorter than the heater and the
box is finite along the axis, so end losses and axial temperature gradients
make the field not strictly two-dimensional. The surface film coefficient
can depend weakly on temperature and on the temperature difference to the
room, which is a few tens of kelvin at $40$ °C and about $14$ K at
$3.9$ °C. Measurement uncertainty of $0.5$ K is much smaller than the
observed $3$ to $6$ K shifts. It would not be justified to claim one cause
from these measurements alone.

<!-- table:ambient_differences -->

| Statistic | Measured (K) | Published model (K) |
| --- | --- | --- |
| Mean | 3.70 | 3.38 |
| Minimum | -0.42 | -0.80 |
| Maximum | 6.37 | 6.12 |
| Matched sensors | 13 | 13 |

### Uncertainties in the published geometry

The paper figures show a box $1.56$ m wide instead of the stated $1.53$ m,
heaters $0.80$ m long with a $0.578$ m winding, and a box axial depth of
$1.06$ m. The stated sand volume of $1.38$ $\mathrm{m^3}$ divided by the
paper box cross-section $1.56\times 1.06$ gives a fill depth of $0.83$ m
below the surface; an insulated bottom at that depth leaves the material
below unknown and is run as a sensitivity. This is not a boundary measured
in the experiment. The linear power is also uncertain: if the stated
$20$ W is total heater power distributed over $0.80$ m, the figure used in
the two-dimensional model is $25$ W/m, and if it is concentrated on the
$0.578$ m winding it is $34.6$ W/m, rather than $20$ W/m. The finite heater
length and axial box depth also make the real field three-dimensional. A
full three-dimensional model is outside this analysis; the two-dimensional
sensitivities below show how sensitive the conclusion is to the linear
power, the width and the implied fill depth.

<!-- table:sensitivities -->

| Sensitivity | Ambient (°C) | MAE (K) | Bias (K) | Max abs (K) |
| --- | --- | --- | --- | --- |
| Width 1.56 m | 40 | 1.93 | 1.51 | 4.57 |
| Width 1.56 m | 3.9 | 2.70 | -2.32 | 6.19 |
| Fill depth 0.83 m (insulated bottom) | 40 | 12.64 | 12.64 | 23.92 |
| Fill depth 0.83 m (insulated bottom) | 3.9 | 9.46 | 9.46 | 18.17 |
| Power 25.0 W/m (20 W / 0.80 m) | 40 | 9.80 | 9.80 | 17.77 |
| Power 25.0 W/m (20 W / 0.80 m) | 3.9 | 6.25 | 6.24 | 16.09 |
| Power 34.6 W/m (20 W / 0.578 m) | 40 | 26.40 | 26.40 | 44.02 |
| Power 34.6 W/m (20 W / 0.578 m) | 3.9 | 23.54 | 23.54 | 41.61 |

Changing the width to $1.56$ m changes the errors by less than about
$0.4$ K, so the stated width is not the source of the difference from the
published column. Insulating a bottom at the $0.83$ m fill depth raises the
$40$ °C MAE to $12.64$ K because the heaters are then closer to an insulated
boundary. Changing the linear power has the largest effect: $25$ W/m leaves
the mean $40$ °C bias at $9.9$ K, and $34.6$ W/m leaves it at $26.5$ K. The
apparent agreement of the $20$ W/m model with the published values is
therefore conditional on how the three-dimensional power is mapped to a
two-dimensional line power. A smaller effective power or three-dimensional
end losses could move the result in the other direction; this cannot be
settled from the tables alone.

## What the numbers support

1. The steady equation with the stated insulated sides and bottom does not
   reproduce the published values; it is about $40$ K too hot.
2. Holding the sides at ambient temperature reproduces the measurements to
   $1.62$ K at $40$ °C and $3.10$ K at $3.9$ °C with no fitted parameter,
   and agrees with the published model column to $1.52$ K and $2.67$ K.
   This boundary was chosen after seeing the insulated case fail.
3. The exact bipolar formula holds for an isothermal cable surface; the
   high-conductivity disk model approaches it on refinement, while the
   uniform-source model approaches $\ln(2u)$. At $u = 3$ the two formulas
   differ by $1.65$ %.
4. A fitted finite wall coefficient goes to the held-side limit, and a
   fitted sand conductivity improves $40$ °C but fails the $3.9$ °C hold-out.
5. A linear model cannot reproduce the measured ambient-dependent rise; the
   data show a few kelvin shift whose cause is not identified.
6. The largest uncertainty in the sand box comparison is the conversion of
   heater power to W/m and the implied fill depth; the two-dimensional model
   cannot represent the finite-length end effects of the real apparatus.

## Exercises

1. A sand box has three heaters of $25$ W/m each, width $1.53$ m and top
   film coefficient $10$ $\mathrm{W/(m^2\ K)}$. What is the mean top surface
   temperature rise in the insulated-side case?
2. For a buried cable with $L = 0.8$ m and $D_e = 0.1$ m, what is $u$ and
   which logarithm appears in the line-source approximation?
3. For soil resistivity $1.0$ $\mathrm{K\ m/W}$ and $u = 3$, compute the
   exact bipolar resistance and the approximation $\ln(2u)/(2\pi)$.
4. A linear model with a temperature rise of $25$ K is moved from $40$ °C
   ambient to $3.9$ °C ambient. What temperature does it predict at the
   sensor if the rise stays fixed, and what does it predict if the rise
   increases by the measured average $3.7$ K?
5. Why does a two-dimensional buried cable problem need such a large box
   for accurate truncation, and what is the expected convergence order of a
   cut-cell circular heater representation?

<details>
<summary>Short answers</summary>

1. Total power $75$ W/m; flux $75/1.53 = 49.02$ $\mathrm{W/m^2}$; rise
   $49.02/10 = 4.90$ K.
2. $u = 2\times 0.8/0.1 = 16$; the approximation is
   $\ln(2u)/(2\pi)$ with $2u = 32$.
3. Exact is $\mathrm{arccosh}(3)/(2\pi) = 0.280550$
   $\mathrm{K\ m/W}$; approximation is $\ln(6)/(2\pi) = 0.285167$
   $\mathrm{K\ m/W}$.
4. Fixed rise: $3.9 + 25 = 28.9$ °C. With a $3.7$ K larger rise:
   $3.9 + 28.7 = 32.6$ °C. The measured rise shift is a few kelvin and the
   linear model does not include it.
5. The source plus a negative image forms a two-dimensional dipole whose
   temperature falls only as $1/r$ at large distance, so the outer boundary
   error decreases slowly as the box is enlarged. A curved cut-cell
   interface is expected to be first order, not second order.

</details>
