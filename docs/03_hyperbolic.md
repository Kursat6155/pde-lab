# Waves, strings, characteristics and a circular membrane

The wave equation describes a disturbance that travels with finite speed.
This page covers the one-dimensional leapfrog method, the characteristics
picture, the plucked string and its Gibbs overshoot, and the normal modes of
a circular membrane. The module is `pdelab.hyperbolic`. Prerequisites are
basic calculus, sine and cosine series, and the idea of an eigenvalue from
`01_elliptic.md`.

## The wave equation and d'Alembert's solution

For a string under tension with wave speed $c$,

$$
\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}.
$$

If the string is infinite and starts with displacement $f(x)$ and velocity
$g(x)$, d'Alembert's formula gives

$$
u(x,t) = \frac{1}{2}\left[f(x-ct)+f(x+ct)\right] + \frac{1}{2c}\int_{x-ct}^{x+ct} g(s)\ ds.
$$

For zero initial velocity the initial shape simply splits into two half-size
copies travelling left and right. A point $(x,t)$ depends only on the initial
interval between $x-ct$ and $x+ct$; these are the two characteristics
$x \pm ct = \mathrm{const}$.

For a string fixed at both ends with length $L$, the standing-wave
solutions are $\sin(n\pi x/L)\cos(n\pi c t/L)$. A string plucked at $x_0$ to
height $h$ starts as two straight pieces and has the Fourier series

$$
u(x,t) = \sum_{n=1}^{\infty} b_n
\sin\left(\frac{n\pi x}{L}\right)
\cos\left(\frac{n\pi c t}{L}\right),
\qquad
b_n = \frac{2 h L^2 \sin(n\pi x_0/L)}
{n^2\pi^2 x_0(L-x_0)}.
$$

The displacement is continuous at the pluck, but its slope jumps from
$h/x_0$ on the left to $-h/(L-x_0)$ on the right. The Fourier series for the
slope therefore has a genuine jump and shows the Gibbs phenomenon.

## The leapfrog scheme and the CFL condition

Discretise space with spacing $\Delta x$ and time with step $\Delta t$:

$$
u_j^{n+1} = 2u_j^n - u_j^{n-1} + r^2\left(u_{j+1}^n - 2u_j^n + u_{j-1}^n\right),
\qquad r = \frac{c\Delta t}{\Delta x}.
$$

The first step uses the Taylor expansion
$u_j^1 = u_j^0 + \Delta t v_j^0 + \tfrac{1}{2}r^2 (u_{j+1}^0 - 2u_j^0 + u_{j-1}^0)$.

The Courant-Friedrichs-Lewy (CFL) condition is $r \le 1$, that is
$\Delta t \le \Delta x/c$. Above it the characteristic cone is not sampled
correctly and the scheme grows without bound. Below it the scheme is stable
and second order in both space and time for smooth waves.

The leapfrog dispersion relation is

$$
\omega_{\mathrm{num}} = \frac{2}{\Delta t}
\arcsin\left(r \sin\frac{k\Delta x}{2}\right).
$$

For long waves $\omega_{\mathrm{num}}/(kc)$ is close to $1$; for shorter
waves the numerical phase speed is slightly too low, so a packet develops
small trailing ripples. This is numerical dispersion, not a physical effect.

![Characteristics, plucked string and Gibbs overshoot](img/string_gibbs.png)

## The characteristics diagram

The characteristics are straight lines $x = x_0 \pm c t$ in the space-time
plane. They divide the plane into regions where the initial data are smooth.
When they meet a fixed end they reflect with a sign change for a Dirichlet
boundary. The left panel of the figure draws the two characteristics that
leave the pluck point at $t = 0$ and their reflections at the fixed ends in
strong colour; a vertical line at the pluck position would not be a
characteristic. The interval of dependence of $(x,t)$ is simply the slice
$[x-ct, x+ct]$ at $t=0$, and the domain of influence of a point spreads
inside the same wedge.

## Worked example: one plucked string

Take $L = 1$ m, pluck at $x_0 = 0.3$ m with height $h = 0.1$ m and
$c = 1$ m/s. The initial slopes are $0.1/0.3 = 0.3333$ on the left and
$-0.1/0.7 = -0.1429$ on the right. The slope jump is the difference,
$0.4762$.

A jump of height $J$ in a Fourier series produces an overshoot of about
$0.08949 J$. Here that is $0.08949\times 0.4762 = 0.0426$ in slope units.
The displacement itself is continuous, so its pointwise error decreases as
more terms are kept; the slope series is the quantity with the classical
Gibbs overshoot. The theoretical limit is

$$
\frac{1}{\pi}\int_0^\pi \frac{\sin t}{t}\ dt - \frac{1}{2} = \frac{\mathrm{Si}(\pi)}{\pi} - \frac{1}{2}
\approx 0.0894899 = 8.949\ \text{percent of the jump}.
$$

The expression $(2/\pi)\mathrm{Si}(\pi) - 1 \approx 0.17898$ is the
overshoot relative to half the jump; dividing it by two gives the fraction
$0.08949$ of the full jump. The code computes both a square-wave partial
sum and the slope series of the plucked string; both approach this limit.

## Exact checks and convergence

With a smooth Gaussian pulse on a domain wide enough that reflections from
the ends are negligible, the leapfrog solution at $t = 0.2$ s matches
d'Alembert to an error that falls as $h^2$. At 320 cells the error is
$3.48\times 10^{-4}$ with Courant number $0.5$. The numerical phase-speed
ratio at $k = 2\pi$ is $0.99999$, confirming that long waves travel at the
right speed while shorter waves are slightly slower.

<!-- table:gibbs -->

| Quantity | Value |
| --- | --- |
| Gibbs limit, fraction of jump | 0.089490 |
| Square series overshoot, 50 terms | 0.089557 |
| Square series overshoot, 200 terms | 0.089494 |
| Plucked slope overshoot, 20 terms | 0.096064 |
| Plucked slope overshoot, 200 terms | 0.090076 |
| Leapfrog wave error, 320 cells | 3.48e-04 |
| Phase-speed ratio at k = 2 pi | 0.99999 |

## Round membrane and Bessel zeros

A circular membrane of radius $R$ fixed at its edge has mode shapes

$$
J_m(k_{mn} r)\cos(m\theta)
\quad\text{or}\quad
J_m(k_{mn} r)\sin(m\theta),
$$

where $J_m$ is the Bessel function of the first kind of order $m$ and
$k_{mn} = j_{mn}/R$ is set by the condition $J_m(j_{mn}) = 0$. The angular
frequency is $\omega_{mn} = c j_{mn}/R$ and the frequency in hertz is
$f_{mn} = c j_{mn}/(2\pi R)$.

The first three zeros for orders $m=0,1,2$ are

$$
j_{0,1} = 2.404826, \qquad
j_{1,1} = 3.831706, \qquad
j_{2,1} = 5.135622.
$$

The radial eigenvalue problem is discretised by finite differences. For
$m = 0$ the centre condition is symmetry, handled by a radial finite-volume
cell; for $m \ge 1$ the regular solution vanishes at the centre and the
radial operator includes the term $m^2/r^2$. The first eigenvalues converge
at second order, and the numerical values at 400 radial cells agree with the
three zeros as shown below. The full mode shapes and the convergence lines
are in the figure.

![Membrane mode shapes and radial eigenvalue convergence](img/membrane_modes.png)

<!-- table:membrane_modes -->

| m | n | Reference zero | Numeric zero (400 cells) | Error | Frequency (Hz) |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 2.404826 | 2.404823 | 2.37e-06 | 0.3827 |
| 1 | 1 | 3.831706 | 3.831698 | 8.42e-06 | 0.6098 |
| 2 | 1 | 5.135622 | 5.135609 | 1.31e-05 | 0.8174 |

Frequencies are quoted for $c = 1$ m/s and $R = 1$ m, so the numerical value
in hertz is $j_{mn}/(2\pi)$. For example, a steel-like membrane with
$c = 100$ m/s and $R = 0.5$ m has its lowest frequency at
$100\times 2.404826/(\pi) \approx 76.55$ Hz, about $76.5$ Hz.

## Exercises

1. A string has $c = 2$ m/s and a grid spacing $\Delta x = 0.05$ m. What is
   the largest stable leapfrog time step?
2. A pulse starts at $x = 0.5$ m with $c = 1$ m/s. Which initial interval
   can influence the point $(0.5, 0.2)$?
3. A circular membrane has radius $R = 0.5$ m and wave speed $c = 200$ m/s.
   What is its lowest natural frequency using $j_{0,1} = 2.404826$?
4. For the plucked string above, what slope overshoot magnitude does the
   Gibbs limit predict, given a slope jump of $0.4762$?
5. For a leapfrog scheme with Courant number $0.5$ and a step of $10$ grid
   cells per wavelength, is the numerical phase speed above or below the
   exact speed?

<details>
<summary>Short answers</summary>

1. $\Delta t \le \Delta x/c = 0.05/2 = 0.025$ s.
2. From $0.5 - 0.2 = 0.3$ m to $0.5 + 0.2 = 0.7$ m.
3. $f = c j_{0,1}/(2\pi R) = 200\times 2.404826/(\pi) \approx 153.1$ Hz.
4. $0.08949 \times 0.4762 \approx 0.0426$.
5. Below; the discrete dispersion relation gives
   $\omega_{\mathrm{num}} \lt c k$ for $0 \lt r \lt 1$, and the difference
   grows as the wavelength becomes shorter.

</details>
