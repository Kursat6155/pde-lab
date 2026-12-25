# The heat equation: theta schemes, stability and ringing

The heat equation describes how a temperature field changes in time when
heat diffuses through a material. This page builds the time-stepping method
used in `pdelab.parabolic`, checks it against exact solutions, and shows two
numerical warnings: an explicit step that is too large grows without bound,
and Crank-Nicolson can ring after a sudden step.

Prerequisites: the finite-volume idea from `01_elliptic.md`, the exponential
function, and a little familiarity with matrices. All main calculations are
shown by hand.

## The equation and the theta family

In one dimension, with volumetric heat capacity $C$ and conductivity $k$,

$$
C \frac{\partial T}{\partial t} = \frac{\partial}{\partial x}
\left(k \frac{\partial T}{\partial x}\right) + q.
$$

The spatial finite-volume operator from the elliptic module is assembled into
a matrix $A$ and a boundary and source vector $b(t)$. With a diagonal mass
matrix $M$ holding $C$ times cell volume, the semi-discrete equation is

$$
M \frac{dT}{dt} + A T = b(t).
$$

The theta scheme evaluates the spatial operator partly at the old time level
and partly at the new one:

$$
\frac{M(T^{n+1} - T^n)}{\Delta t}
= \theta (b^{n+1} - A T^{n+1}) + (1-\theta)(b^n - A T^n).
$$

Three values matter:

- $\theta = 0$ is forward Euler, called the explicit scheme. Each new value
  uses only old values, so no linear system is solved per step.
- $\theta = 1$ is backward Euler, called implicit Euler. It is first order in
  time and unconditionally stable.
- $\theta = 1/2$ is Crank-Nicolson, second order in time and also
  unconditionally stable. It can oscillate near a discontinuity.

Boundary values may depend on time. The matrix $A$ contains the geometric
conductances of Dirichlet and Robin faces; only the right-hand side changes
when a boundary value changes. The code evaluates callables of time at each
time level, which is enough for periodic surface temperature or changing
heater power later on. Each step solves a sparse linear system, factorised
once for a constant matrix.

## Explicit stability limit

To see where the explicit limit comes from, insert a single grid mode
$\exp(i k x)$ into forward Euler. In one dimension the amplification factor is

$$
G = 1 - \frac{4 k_{\mathrm{cond}} \Delta t}{C \Delta x^2}
\sin^2\left(\frac{k\Delta x}{2}\right).
$$

The worst mode has $\sin^2 = 1$, and $|G| \le 1$ requires

$$
\Delta t \le \frac{C \Delta x^2}{2 k}
= \frac{\Delta x^2}{2\alpha},
$$

where $\alpha = k/C$ is thermal diffusivity. In two dimensions the two
directions add, giving $1/4$ instead of $1/2$. This is a hard limit, not a
rule of thumb: just above it the highest grid frequency grows exponentially.

The figure and table below deliberately put the explicit scheme on both sides
of the limit. On a 100-cell grid with $\Delta x = 0.01$ m and
$\alpha = 1$ $\mathrm{m^2/s}$, the limit is $5.0\times 10^{-5}$ s. At
$\Delta t = 0.9$ times the limit a narrow initial pulse decays smoothly. At
$\Delta t = 1.05$ times the limit the maximum temperature has grown from
about $0.78$ to $92$ after 120 steps.

![Explicit stability failure and Crank-Nicolson ringing](img/parabolic_stability.png)

## Crank-Nicolson ringing on a step

Crank-Nicolson is second order, but it is not monotone for a large time step.
For a high-frequency mode, the amplification factor approaches $-1$ as
$\Delta t$ grows. A sudden step contains high frequencies, so one large
Crank-Nicolson step can produce a negative undershoot and an overshoot that
are absent from the true heat solution and absent from implicit Euler.

On an 80-cell grid a step from $1$ to $0$ at the centre, stepped once with
$\Delta t = 0.01$ s, gives a minimum of $-0.824$ and a maximum of $0.917$ with
Crank-Nicolson, while implicit Euler stays between $0.0004$ and $0.884$.
This is the practical meaning of ringing: the number is stable but not
physical near a jump.

## Exact checks

The solver is checked in three independent ways.

1. **Separated mode decay.** With zero temperatures on both ends of a
   length-$L$ interval, the initial profile $\sin(\pi x/L)$ evolves exactly as

   $$
   T(x,t) = e^{-\alpha (\pi/L)^2 t}\sin\left(\frac{\pi x}{L}\right).
   $$

   A two-dimensional product mode has an extra factor of two in the decay
   rate. Crank-Nicolson with $\Delta t$ proportional to $\Delta x$ gives
   second order in both space and time.
2. **Similarity solution of a half space.** If the surface temperature is
   raised at $t = 0$ to $T_s$, the temperature at depth $x$ is

   $$
   T(x,t) = T_s\ \mathrm{erfc}\left(\frac{x}{2\sqrt{\alpha t}}\right),
   $$

   where $\mathrm{erfc}$ is the complementary error function. The boundary at
   large depth is placed far enough away that its influence is tiny at the
   comparison time.
3. **Periodic surface temperature.** With $T(0,t) = T_s\cos(\omega t)$ the
   temperature inside is a damped wave:

   $$
   T(x,t) = T_s e^{-\beta x}\cos(\omega t - \beta x),
   \qquad \beta = \sqrt{\frac{\omega}{2\alpha}}.
   $$

   The amplitude decays by $e^{-\beta x}$ and the wave lags the surface by
   $\beta x$ radians. For $\omega = 2\pi$ rad/s and $\alpha = 1$ the lag at
   $x = 1$ m is $\beta = 1.772$ rad and only about $17$ % of the surface
   amplitude remains.

<!-- table:parabolic_checks -->

| Quantity | Value |
| --- | --- |
| Explicit stability limit dt (s) | 5.00e-05 |
| Stable explicit final abs(T) max | 0.068 |
| Unstable explicit final abs(T) max | 92.4 |
| Crank-Nicolson minimum on step | -0.824 |
| Implicit Euler minimum on step | 0.0004 |
| Crank-Nicolson maximum on step | 0.917 |
| Separated mode error, 80 cells | 1.81e-05 |
| Similarity erfc error, 160 cells | 9.09e-05 |
| Periodic surface error, 96 cells | 7.21e-04 |
| Thermal phase lag at x = 1 m (rad) | 1.772 |

The observed convergence orders in `results/convergence.json` are $2.00$ for
the one-dimensional mode, $1.96$ for the two-dimensional mode, $2.00$ for the
similarity solution and $2.00$ for the periodic surface wave. The
two-dimensional value is within the $0.1$ tolerance of second order and is
not marked below expected.

## Worked example: a wall heated by a periodic surface

Suppose a soil surface is at $T_s = 5$ K above the mean and oscillates with a
period of one day, $\omega = 2\pi / 86400 = 7.272\times 10^{-5}$ rad/s.
With $\alpha = 5\times 10^{-7}$ $\mathrm{m^2/s}$,

$$
\beta = \sqrt{\frac{\omega}{2\alpha}}
= \sqrt{\frac{7.272\times 10^{-5}}{1\times 10^{-6}}}
= \sqrt{72.72} = 8.53\ \mathrm{m^{-1}}.
$$

The amplitude falls to $e^{-1} = 37$ % at depth $1/\beta = 0.117$ m, and at
that depth the temperature maximum lags by $1$ rad (about $3.8$ h). For
contrast, the yearly wave with $\omega = 2\pi/(365.25\times 86400)
= 1.991\times 10^{-7}$ rad/s has $\beta = 0.446$ m$^{-1}$, a $1/e$ depth
of $2.24$ m, and a lag of $1$ rad that corresponds to $58$ days. This is
the damped thermal wave checked numerically above.

## Exercises

1. A grid has $\Delta x = 0.02$ m and $\alpha = 10^{-6}$ $\mathrm{m^2/s}$.
   What is the largest stable explicit time step in one dimension?
2. For the same material, what is the largest stable explicit step in two
   dimensions on a square grid with the same spacing?
3. At what depth is the amplitude of a daily surface wave reduced to $10$ %
   if $\beta = 8.53$ $\mathrm{m^{-1}}$?
4. For a half space with $T_s = 1$, $\alpha = 1$ and $t = 1$, what is $T$ at
   $x = 1$?
5. Why can Crank-Nicolson give a negative temperature after a step from $1$
   to $0$, while implicit Euler does not?

<details>
<summary>Short answers</summary>

1. $\Delta t \le \Delta x^2/(2\alpha) = 0.0004/(2\times 10^{-6}) = 200$ s.
2. $\Delta t \le \Delta x^2/(4\alpha) = 0.0004/(4\times 10^{-6}) = 100$ s.
3. $e^{-\beta x} = 0.1$ gives $x = \ln 10/\beta = 2.303/8.53 = 0.270$ m.
4. $x/(2\sqrt{\alpha t}) = 0.5$, so $T = \mathrm{erfc}(0.5) = 0.4795$.
5. The Crank-Nicolson amplification factor for the highest grid frequency is
   close to $-1$ for a large time step, so the sign alternates from step to
   step. Implicit Euler has a positive amplification factor between $0$ and
   $1$ for every mode.

</details>
