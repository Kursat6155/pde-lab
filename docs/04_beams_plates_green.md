# Beams, plates and Green functions

This page covers three classical problems that reuse the elliptic solver:
the free vibration of a clamped-free beam, the deflection of a simply
supported square plate, and Green functions for point and line sources. The
modules are `pdelab.beams` and `pdelab.green`. Prerequisites are the
biharmonic operator idea from `00_basics.md`, ordinary derivatives of a
fourth order, and the concept of an eigenvalue.

## Clamped-free beam

An Euler-Bernoulli beam of length $L$ with flexural rigidity $EI$ and mass
per unit length $\rho A$ satisfies, for a free vibration with angular
frequency $\omega$,

$$
EI \frac{d^4\phi}{dx^4} = \rho A \omega^2 \phi.
$$

Writing $\beta^4 = \rho A \omega^2/(EI)$, the mode shape is a combination of
$\cos(\beta x)$, $\sin(\beta x)$, $\cosh(\beta x)$ and $\sinh(\beta x)$. A
beam clamped at $x = 0$ and free at $x = L$ has

$$
\phi(0) = 0, \quad \phi'(0) = 0, \quad
\phi''(L) = 0, \quad \phi'''(L) = 0.
$$

These four conditions give the classical frequency equation

$$
\cos(\beta L)\cosh(\beta L) + 1 = 0,
$$

whose first roots are

$$
\beta_1 L = 1.875104, \qquad
\beta_2 L = 4.694091, \qquad
\beta_3 L = 7.854757.
$$

The frequencies then follow from $\omega_n = (\beta_n L)^2 \sqrt{EI/(\rho A)}/L^2$. The ratio of the second to first frequency is
$(4.694091/1.875104)^2 \approx 6.267$, which is why a clamped-free
cantilever has widely spaced overtones.

For the numerical check the fourth derivative is replaced by the five-point
stencil

$$
\phi_i'''' \approx \frac{\phi_{i-2} - 4\phi_{i-1} + 6\phi_i - 4\phi_{i+1} + \phi_{i+2}}{h^4}.
$$

The clamped conditions eliminate ghost points at $x = 0$; the free
conditions express $\phi_{N+1}$ and $\phi_{N+2}$ through the last interior
values. The result is a matrix whose eigenvalues are $(\beta h)^4$. Sorting
the positive eigenvalues gives the roots above. With 320 cells the first
three roots are accurate to better than $4\times 10^{-4}$.

## Simply supported square plate by two Poisson solves

A thin plate on a simply supported edge has zero deflection and zero normal
bending moment. For a square of side $a$ with uniform pressure $q$ and
rigidity $D$,

$$
D \nabla^4 w = q,
\qquad w = 0 \text{ and } \nabla^2 w = 0 \text{ on the edge}.
$$

The trick is to introduce the auxiliary field $\phi = \nabla^2 w$. Then

$$
\nabla^2 \phi = \frac{q}{D},
\qquad \phi = 0 \text{ on the edge},
$$

followed by

$$
\nabla^2 w = \phi,
\qquad w = 0 \text{ on the edge}.
$$

Each equation is a Poisson problem with zero Dirichlet boundary values, so
the elliptic solver can be called twice. The centre deflection of a simply
supported square plate is

$$
w_{\mathrm{centre}} = 0.00406235 \frac{q a^4}{D}.
$$

The numerical coefficient at 160 cells is $0.00406233$, within
$1.5\times 10^{-8}$ of the reference value. For example, a $1$ m square
plate with $q = 1000$ $\mathrm{N/m^2}$ and $D = 100$ $\mathrm{N\ m}$ deflects
$0.0406$ m at the centre in this linear theory; real plates would also have
large-deflection and membrane effects.

<!-- table:beam_plate -->

| Quantity | Numeric | Reference | Error |
| --- | --- | --- | --- |
| beta L, mode 1 | 1.875096 | 1.875104 | 7.63e-06 |
| beta L, mode 2 | 4.693993 | 4.694091 | 9.84e-05 |
| beta L, mode 3 | 7.854410 | 7.854757 | 3.47e-04 |
| Square plate coefficient q a^4 / D | 0.00406233 | 0.00406235 | 1.53e-08 |

## Green functions

A Green function is the response to a unit point source. In two dimensions
the fundamental solution of $-k \nabla^2 G = \delta$ is

$$
G = -\frac{1}{2\pi k}\ln r + \mathrm{constant}.
$$

For a half plane $y \gt 0$ with a source at $(x_0,y_0)$ and zero temperature
on the boundary $y = 0$, the method of images places a negative source at
$(x_0,-y_0)$:

$$
G_{\mathrm{D}}(x,y) = \frac{1}{2\pi k}
\ln\frac{\sqrt{(x-x_0)^2 + (y+y_0)^2}}
{\sqrt{(x-x_0)^2 + (y-y_0)^2}}.
$$

On $y = 0$ the two distances are equal, so $G_{\mathrm{D}} = 0$ exactly.
For an insulated boundary the image has the same sign, which makes the
normal derivative vanish at the boundary (up to an additive constant set by
a reference distance). A three-dimensional point source has $1/(4\pi k r)$
and the same image rule.

A line source switched on at $t = 0$ in an infinite medium is the transient
counterpart. Its temperature rise is

$$
T(r,t) = \frac{q'}{4\pi k}
E_1\left(\frac{r^2}{4\alpha t}\right),
\qquad
E_1(x) = \int_x^{\infty} \frac{e^{-s}}{s}\ ds.
$$

$E_1$ is the exponential integral. At $r = 1$ m, $t = 2$ s with $q' = k = 1$
and $\alpha = 1$, the result is $0.129188$ K m/W. The singularity at $r = 0$
is logarithmic and the temperature grows without limit in an infinite
medium because heat has nowhere steady to go. The radial heat solver
reproduces this solution and is included in the convergence study.

<!-- table:green -->

| Quantity | Value |
| --- | --- |
| Half-plane boundary max abs(G) | 0.0e+00 |
| Sample point G(0.5, 0.7) | 0.267961 |
| Line source T(r=1, t=2), q = k = alpha = 1 | 0.129188 |
| Exponential integral E1(1) | 0.219384 |

The convergence study uses the point source in a half plane with exact
Dirichlet values on the outer box: the observed order is $2.05$. The
line-source transient gives $1.88$, slightly below two because the point
source is regularised in the innermost radial cell and the cell-centred
radial operator has a weak pre-asymptotic term near the origin.

## Worked example: beam frequency scaling

If a steel beam has $L = 1$ m, $EI = 200$ $\mathrm{N\ m^2}$ and
$\rho A = 2$ kg/m, then $\sqrt{EI/(\rho A)} = 10$ $\mathrm{m^2/s}$ and the
first angular frequency is

$$
\omega_1 = \frac{(1.875104)^2 \times 10}{1^2}
\approx 35.16\ \mathrm{rad/s},
$$

or $f_1 = \omega_1/(2\pi) \approx 5.60$ Hz. Doubling the length divides the
frequency by $4$, because the frequency scales as $1/L^2$.

## Exercises

1. What is the frequency ratio $f_2/f_1$ for the clamped-free beam?
2. A simply supported square plate of side $a = 1$ m carries
   $q = 1000$ $\mathrm{N/m^2}$ with $D = 100$ $\mathrm{N\ m}$. What is the
   centre deflection?
3. What is the value of the Dirichlet half-plane Green function on the
   boundary $y = 0$?
4. For a line source with $q' = 1$, $k = 1$, $\alpha = 1$ at $r = 1$ m and
   $t = 2$ s, what is $E_1(1/8)/(4\pi)$?
5. Why does the insulated half-plane use the same image sign as the source?

<details>
<summary>Short answers</summary>

1. $(4.694091/1.875104)^2 = 6.267$.
2. $w = 0.00406235\times 1000\times 1^4/100 = 0.04062$ m, about $40.6$ mm.
3. Zero, because the distances to source and image are equal on $y = 0$.
4. $0.129188$ K m/W.
5. With the same sign the potential is symmetric about $y = 0$, so its
   normal derivative, and hence the flux, is zero on the boundary.

</details>
