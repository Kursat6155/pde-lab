# Loading in time: a buried cable step by step

This page takes the steady buried-cable problem from `05_buried_cable.md`
and lets the load vary in time. The solver uses the two-dimensional
finite-volume heat operator of `pdelab.elliptic` with the theta time
scheme, in the module `pdelab.cable_transient`. The cable data are an
**illustrative** set for teaching, not a product or a particular
installation.

Prerequisites: the steady cable geometry and the heat equation from
`02_parabolic.md` and `05_buried_cable.md`, and the exponential integral
from `04_beams_plates_green.md`.

## Illustrative cable assumptions in one place

Every material and geometry value used in the time-dependent and nonlinear
pages is listed below. Dielectric losses and screen/sheath losses are
neglected; there is one isolated cable, so mutual heating of adjacent
cables and a cable spacing are not modelled. The temperature coefficient
refers to the conductor resistance at 20 °C.

<!-- table:cable_assumptions -->

| Assumption | Value | Unit |
| --- | --- | --- |
| Conductor area | 4.0e-04 | m2 |
| Conductor resistance at 20 °C | 4.310e-05 | ohm/m |
| Conductor resistance coefficient | 0.00393 | 1/K |
| Conductor outer radius | 0.01128 | m |
| Insulation outer radius | 0.0220 | m |
| Sheath outer radius | 0.0250 | m |
| Conductor conductivity | 400 | W/(m K) |
| Insulation conductivity | 0.286 | W/(m K) |
| Sheath conductivity | 0.20 | W/(m K) |
| Soil conductivity | 1.00 | W/(m K) |
| Conductor volumetric heat capacity | 3.45e+06 | J/(m3 K) |
| Insulation volumetric heat capacity | 2.40e+06 | J/(m3 K) |
| Sheath volumetric heat capacity | 1.70e+06 | J/(m3 K) |
| Soil volumetric heat capacity | 2.00e+06 | J/(m3 K) |
| Burial depth to axis | 0.80 | m |
| Soil resistivity | 1.00 | K m/W |
| Maximum conductor temperature | 90 | °C |
| Reference ground temperature | 20 | °C |
| Critical soil temperature | 50 | °C |
| Dry soil conductivity factor | 0.4 | - |
| Spacing | single isolated cable; mutual heating of adjacent cables is neglected | - |
| Dielectric losses | neglected | - |
| Screen and sheath losses | neglected | - |

The conductor is a solid copper cylinder of area $4.0\times 10^{-4}$
$\mathrm{m^2}$ ($22.6$ mm diameter, since $\sqrt{4A/\pi} = 0.0226$ m);
XLPE insulation and a sheath are
homogeneous concentric layers. The soil is a homogeneous half-space with
Dirichlet ground surface temperature equal to the 20 °C reference. The
finite domain is a stretched box $40$ m wide and $24$ m deep; the outer
sides and bottom are also held at zero rise, which is far enough that the
steady result agrees with the analytic resistance to 0.05 %. The grid has
$26{,}928$ cells with $1.5$ mm spacing around the cable. Cut cells use the
area fractions of the layers and the area-weighted harmonic mean of the
layer conductivities; the heat capacity is the area-weighted arithmetic
mean.

## Exact line-source check with an image

For a line source switched on at $t = 0$ in a half-space with a zero
temperature ground surface, the method of images gives the temperature rise

$$
T(r,t) = \frac{q'}{4\pi k}
\left[
E_1\left(\frac{r^2}{4\alpha t}\right) -
E_1\left(\frac{r_i^2}{4\alpha t}\right)
\right],
$$

where $r$ is the distance to the source, $r_i$ the distance to its mirror
image above the surface, $q'$ the linear power in W/m, and
$E_1(x) = \int_x^\infty e^{-s}/s\ ds$. As $t$ becomes large the two
exponential integrals approach $-\gamma - \ln x$, so the difference tends to

$$
T(r,\infty) = \frac{q'}{2\pi k}\ln\frac{r_i}{r}
\approx \frac{q'}{2\pi k}\ln(2u),
$$

the line-source approximation from the steady cable page, not the exact
isothermal-surface bipolar value. The 2D grid uses a homogeneous soil with a $5$ mm radius source disk at
$0.8$ m depth, probes at $0.05$ m around it, and logarithmic time steps from
one second to ten years with ratio $1.12$. The grid has $16008$ cells on a
$30\times20$ m box, with $4$ mm cells in a $60$ mm window around the cable
and stretching factor $1.12$. The comparison is:

<!-- table:cable_line_source -->

| Time (h) | Numeric (K m/W) | Exact (K m/W) | Max probe error (K m/W) | Relative error |
| --- | --- | --- | --- | --- |
| 1.0 | 0.062865 | 0.063649 | 7.85e-04 | 1.23e-02 |
| 24.0 | 0.290663 | 0.292292 | 1.65e-03 | 5.63e-03 |
| 168.0 | 0.441096 | 0.442824 | 1.76e-03 | 3.96e-03 |
| 720.0 | 0.515896 | 0.516671 | 8.45e-04 | 1.63e-03 |
| 8766.0 | 0.548929 | 0.548394 | 5.55e-04 | 1.00e-03 |
| 87660.0 | 0.551763 | 0.551267 | 5.16e-04 | 9.28e-04 |

The largest relative error over the six checkpoints is $1.23$ % at one hour;
at one day it is $0.56$ % and at one year and ten years it is about $0.1$ %.
The exact line-source steady limit is $0.551589$ K m/W. At ten years the
numerical value is $0.551763$ K m/W against the exact finite-time transient
$0.551267$ K m/W. A coarser, more strongly stretched grid gives $0.553047$ K m/W, which is
$0.00146$ K m/W **above** the exact steady limit, so finite observation time
cannot explain it: a finite-time line source approaches its steady limit
from below. Varying one factor at a time on that coarse grid shows the real
cause is the aggressively stretched grid outside the small fine window,
not the source disc or the box:

<!-- table:line_source_cause -->

| Variation | Description | Cells | Steady mean (K m/W) | Change or bias (K m/W) |
| --- | --- | --- | --- | --- |
| Coarser grid | h = 3 mm, window 30 mm, growth 1.18 | 9646 | 0.553158 | +0.000000 |
| Bilinear interpolation | exact log field at probe points | - | - | +0.000180 |
| finer source grid | h_fine 0.003 -> 0.0015 m | 16184 | 0.552930 | -0.000227 |
| slower stretching | growth 1.18 -> 1.10 | 20382 | 0.552010 | -0.001148 |
| wider fine window | half_window 0.03 -> 0.08 m | 17220 | 0.552474 | -0.000684 |
| smaller source disc | source_radius 0.005 -> 0.0025 m | 9646 | 0.553158 | +0.000000 |
| larger box | box 40x30 -> 80x60 m | 11020 | 0.553350 | +0.000193 |
| Improved grid | h = 4 mm, window 60 mm, growth 1.12, box 30 x 20 m | 16008 | 0.551784 | -0.001374 |


The bilinear interpolation of the logarithmic field contributes about
$+0.00018$ K m/W. Refining the fine grid alone changes the result by only
$-0.00023$ K m/W because the cells at the probe radius and in the far field
remain stretched; reducing the stretching factor from $1.18$ to $1.10$
removes $-0.00115$ K m/W and widening the fine window removes
$-0.00068$ K m/W. Changing the source-disc radius by a factor of two leaves
the steady value unchanged, and enlarging the box moves it slightly up
($+0.00019$ K m/W), so neither explains the excess. The improved grid has a
steady excess of only $+0.000195$ K m/W over the continuum value. Halving
the time-step ratio from $1.12$ to $1.06$ changes the checkpoints by at most
$0.0011$ K m/W (at seven days, $0.25$ %); at ten years the time-step change
is $5\times10^{-6}$ K m/W. For comparison, the exact isothermal-surface
bipolar resistance for the illustrative outer diameter
$D = 2r_s = 0.05$ m at depth $0.8$ m is $0.661868$ K m/W (the external part
of the cable model).

## Cable steady limit

The cable model includes the internal cylindrical layers as well as the
soil. The steady resistance from the 2D finite-volume solve is compared with
the analytic cylindrical resistances of the insulation and sheath plus the
exact bipolar external resistance with outer diameter $0.05$ m:

<!-- table:cable_steady -->

| Quantity | Value (K m/W) | Difference (%) |
| --- | --- | --- |
| 2D PDE total resistance | 1.134608 | -0.047 |
| Analytic total (layers + bipolar) | 1.135146 | 0 |
| Analytic internal layers | 0.473278 | - |
| Analytic external bipolar | 0.661868 | - |
| PDE external estimate | 0.661329 | -0.081 |

The total PDE value is $1.134608$ K m/W against $1.135146$ K m/W analytic, a
difference of $-0.047$ %. The steady limit of the transient is therefore the
bipolar result within the grid error shown. The dispersion is small enough
that the fitted temperature rises are not dominated by grid error.

## Daily load cycle and cyclic rating factor

A daily load shape $f(t)$ is defined in 24 hourly values with peak $1.0$ and
mean $0.771$; the conductor heating is proportional to the current squared,
so the power shape is $f^2$ with mean $0.6244$. For a linear time-invariant
problem the temperature follows from the step response $S(t)$: the response
to a unit power step is computed once, and for any load history the
temperature is the Stieltjes convolution

$$
T_{\mathrm{rise}}(t) = \int_0^t S(t-\tau)\ \frac{d q(\tau)}{d\tau}\ d\tau.
$$

The step response is recomputed with implicit Euler and small early steps:
$1/128$ h to 4 h, $1/32$ h to 12 h, $1/8$ h to 24 h, and 1 h after that.
The time-step study compares this with uniform and coarser schedules:

<!-- table:cable_step_study -->

| Scheme | 1 h | 2 h | 4 h | 8 h | 12 h | 24 h | Max relative error, first 24 h (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform 1 h | 0.435586 | 0.586701 | 0.696803 | 0.772182 | 0.809691 | 0.869657 | 18.53 |
| uniform 1/4 h | 0.506854 | 0.626388 | 0.710660 | 0.777021 | 0.812611 | 0.871000 | 5.21 |
| uniform 1/16 h | 0.528246 | 0.635583 | 0.713657 | 0.778174 | 0.813323 | 0.871332 | 1.20 |
| adaptive, twice step size | 0.533763 | 0.637774 | 0.714379 | 0.778317 | 0.813383 | 0.871181 | 0.17 |
| adaptive production | 0.534687 | 0.638134 | 0.714498 | 0.778435 | 0.813471 | 0.871312 | 0.00 |


A uniform 1 h step is far too coarse: its peak error in the first 24 hours is
$18.5$ %, while the adaptive schedule with twice the production step size
differs from production by at most $0.17$ % over the first 24 hours. The
production schedule is finer still, so the step response is converged to
better than $0.5$ % at every hour. In discrete form, if $\Delta q_k$ are the
load values on intervals or jumps at boundaries, then
$T_N = \sum_{k=0}^{N-1} \Delta q_k S_{N-k}$. This is linear superposition:
one computed step response gives every load history. The code verifies it
against direct time stepping on an 8-day profile; the maximum difference is
$1.8\times 10^{-15}$ K m/W. The periodic steady part is obtained by
convolving the same step response with the repeated piecewise-constant
hourly load, including the jumps at hour boundaries.

The peak rise of the periodic daily cycle is $0.972204$ K m/W at the end of
hour 18, compared with the steady rise at the same peak current $1.134608$
K m/W. The largest value evaluated inside the hours is $0.971990$ K m/W at
$17.984$ h, $0.02$ % lower, so there is no higher inside-hour peak. The peak
temperature at the cyclic peak current is therefore lower than the steady
value at the same peak current:

<!-- table:cable_daily -->

| Quantity | Value |
| --- | --- |
| Mean squared daily load factor | 0.6244 |
| Periodic peak rise per W/m (K m/W) | 0.972204 |
| Peak end-of-hour rise (K m/W) | 0.972204 |
| Peak inside-hour rise (K m/W) | 0.971990 |
| Peak time (h) | 18.0 |
| Steady rise at the same peak current (K m/W) | 1.134608 |
| Peak-to-steady ratio | 0.8569 |
| Cyclic rating factor | 1.0803 |
| Steady temperature at same peak current (°C) | 101.69 |
| Reduction from steady to cyclic peak (K) | 11.69 |
| Superposition max difference (K m/W) | 1.78e-15 |
| Periodic peak time-step error (K m/W) | 1.46e-04 |

The cyclic rating factor is $\sqrt{S_{\mathrm{steady}}/S_{\mathrm{cycle,peak}}}
= 1.0803$: the peak current of the daily cycle may be higher than the
continuous rating by this factor, $8.03$ %, because the cable does not stay
at the peak. Equivalently, carrying the same peak current continuously would
give $101.69$ °C at steady state instead of the periodic peak of 90 °C, a
reduction of $11.69$ K by the daily cycle. The simulation uses implicit
Euler with the adaptive early steps above and a fixed factorised matrix per
step size; the stiff conductor cells would ring with Crank-Nicolson on such
a large step, as the earlier stability page warns. The time-step error of
the periodic peak, estimated from the schedule with twice the step size, is
$1.46\times 10^{-4}$ K m/W.

<!-- table:cable_step -->

| Time (h) | Step response (K m/W) |
| --- | --- |
| 1 | 0.534687 |
| 2 | 0.638134 |
| 4 | 0.714498 |
| 8 | 0.778435 |
| 12 | 0.813471 |
| 24 | 0.871312 |
| 48 | 0.927554 |
| 72 | 0.960290 |
| 120 | 1.000488 |
| 168 | 1.025311 |
| 240 | 1.049062 |
| 336 | 1.068337 |

![Step response, daily cycle and emergency overload](img/cable_transient.png)

## Emergency overload from a preloaded cable

The emergency overload test starts from the same linear superposition: the
preload is already steady and the overload adds a known step of power.

Starting from a steady 75 % preload, the conductor is at

$$
T_{\mathrm{pre}} = 20 + (90-20)\times 0.75^2 = 59.375\ \text{°C}.
$$

Switching to a higher current $I$ changes the power step by the factor
$I^2/0.75^2$; the same refined step response gives the temperature history.
The time to reach the 90 °C limit is found by linear interpolation between
the dense early steps. The time-step error is estimated by repeating the
crossing with the schedule that has twice the step size.

<!-- table:cable_emergency -->

| Overload fraction | Time to 90 °C (h) | Coarse time (h) | Time-step error (h) | T at 0.5 h (°C) | T at 1 h (°C) |
| --- | --- | --- | --- | --- | --- |
| 1.2 | 1.204 | 1.210 | 0.0056 | 81.2 | 88.3 |
| 1.5 | 0.281 | 0.284 | 0.0027 | 101.4 | 115.0 |

A 150 % overload reaches 90 °C in $0.281$ h (17 min) with a time-step error
of $0.003$ h, while 120 % lasts $1.204$ h with a time-step error of $0.006$
h. These numbers apply to the illustrative cable with its fixed $R_{20}$
resistance; in `08_when_it_becomes_nonlinear.md` the conductor resistance is
allowed to grow with temperature, which steepens the overload and creates a
critical current.

## Exercises

1. Write the line-source-with-image expression at $r = 0.05$ m, $r_i = 1.6$
   m, $t = 1$ h with $k = 1$ $\mathrm{W/(m\ K)}$, $\alpha = 5\times10^{-7}$
   $\mathrm{m^2/s}$ and $q' = 1$ W/m. What is the immediate response?
2. A daily cycle has mean squared load factor $0.6244$. If the steady
   thermal resistance is $1.1346$ K m/W and the cyclic peak response is
   $0.9722$ K m/W, what is the cyclic rating factor?
3. The steady temperature at the cyclic peak current is $101.69$ °C and the
   cyclic peak temperature is 90 °C. How many kelvin does the daily load
   cycle reduce the peak for the same peak current?
4. Starting at a 75 % preload, how much extra power factor is applied when
   the current rises to 150 %? Use the step response to explain why the
   temperature is higher than at 120 % for the same time.
5. Why is implicit Euler preferred to Crank-Nicolson for the cable grid with
   one-hour time steps?

<details>
<summary>Short answers</summary>

1. $T = [E_1(0.05^2/(4\alpha t)) - E_1(1.6^2/(4\alpha t))]/(4\pi)
   \approx 0.064$ K m/W; the image term is negligible at one hour.
2. $\sqrt{1.1346/0.9722} = \sqrt{1.1671} = 1.0803$.
3. $101.69 - 90 = 11.69$ K.
4. Relative to the preload power $0.75^2 = 0.5625$, 150 % applies an extra
   factor $(1.5^2 - 0.75^2)/0.75^2 = 3.0$ of the preload power (the new
   power is four times the preload), compared with
   $(1.2^2 - 0.75^2)/0.75^2 = 1.56$ for 120 %. The larger added power step
   produces a higher temperature at the same time and reaches 90 °C sooner.
5. The conductor cells are very small and have a tiny diffusion time, so
   the system is stiff. Crank-Nicolson has an amplification factor near
   $-1$ for those modes and rings on a large step; implicit Euler is
   L-stable and damps them, at the cost of first-order time accuracy.

</details>
