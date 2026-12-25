# Heat in real ground: one parameter from the 5 cm record

This page tests whether the one-dimensional heat equation can predict the
measured soil temperature at 20, 50 and 100 cm using only the measured
temperature at 5 cm and one fitted parameter, the thermal diffusivity. The
module is `pdelab.soil`; the data are loaded by `pdelab.data`. The final
section uses the measured 100 cm temperature to ask what a fixed summer ground
temperature is worth for a steady cable rating. The illustration is an
illustrative cable and is not a rating method for real installations.

Prerequisites: the heat equation and the theta scheme from `02_parabolic.md`,
basic statistics for the fit, and the annual-wave formula below.

## The idea in plain words

The ground surface is heated and cooled by the weather, and heat diffuses
downward. If the material has a constant thermal diffusivity $\alpha$, the
temperature below the surface satisfies the one-dimensional heat equation

$$
\frac{\partial T}{\partial t}
= \alpha \frac{\partial^2 T}{\partial z^2},
$$

where $z$ is depth below the surface. We do not know the surface temperature
at $z = 0$; we only know the measured temperature at $z = 0.05$ m. The model
therefore starts at that depth: the measured 5 cm series is the Dirichlet
top boundary, the bottom is placed 15 m below the surface with zero flux, and
the only material parameter is $\alpha$. The 20, 50 and 100 cm measurements
are never used to drive the model.

## A hand-worked annual wave

A surface temperature that varies sinusoidally at angular frequency
$\omega$ produces a damped wave in a homogeneous half-space:

$$
T(z,t) = T_0 + A_0 e^{-z/d}\cos\left(\omega t - \frac{z}{d}\right),
\qquad d = \sqrt{\frac{2\alpha}{\omega}}.
$$

The damping depth $d$ controls both the amplitude decay and the phase lag.
For an annual period, $\omega = 2\pi/(365.25\times 86400) = 1.991\times
10^{-7}$ rad/s. Take $\alpha = 1.0\times 10^{-6}$ $\mathrm{m^2/s}$. Then

$$
d = \sqrt{\frac{2\times 10^{-6}}{1.991\times 10^{-7}}}
= 3.17\ \mathrm{m}.
$$

Between 5 cm and 100 cm the path is $\Delta z = 0.95$ m. The amplitude ratio
is $e^{-0.95/3.17} = 0.741$ and the phase lag is $0.95/3.17 = 0.300$ rad.
The measured 2012-2015 annual amplitudes at 5 cm and 100 cm are $12.205$ K
and $9.102$ K, ratio $1.341$, and their fitted phase lag is $0.285$ rad.
Those two measured features give independent estimates of $\alpha$.

## Method and numerical checks

The solver uses the finite-volume operator of `pdelab.elliptic` in one
dimension with Crank-Nicolson time stepping and the theta scheme. The grid
uses 1 cm cells to 1.5 m below the 5 cm sensor and stretches geometrically
below that. The model is started on 2012-01-01 with a uniform initial
profile equal to the mean 5 cm temperature of the first years and run through
2014 as a **spin-up**; those first years remove the initial transient. The
diffusivity is then fitted continuously with a bounded scalar optimiser on
2015 only, minimising the MAE at 100 cm. The years 2016-2025 are held out.

The DWD file description gives the timestamp as `YYYYMMDDHH24` in UTC but
does not settle from the files whether it marks the start or the end of the
hourly interval. All depths in the file share one convention, so a common
one-hour shift of every series and the time axis cancels and has no effect on
the comparison. The test below shifts only the 5 cm driver relative to the
deeper targets, which checks that the depths are aligned with each other; it
does not identify the absolute UTC convention.

The bottom depth is checked by running the same model with the bottom at 10,
15 and 20 m. The maximum difference at 100 cm between the 15 m and 20 m runs
over 2016-2025 is $0.016$ K, and at 20 cm it is $0.002$ K, so the bottom
boundary does not matter at the measurement depths. The fitted values and
grid are:

<!-- table:soil_fit -->

| Quantity | Value |
| --- | --- |
| Fitted diffusivity (m^2/s) | 1.0762e-06 |
| 2015 MAE at 100 cm (K) | 0.112 |
| Objective evaluations | 12 |
| Search bounds (m^2/s) | 5.0e-08 to 2.0e-06 |
| Fit rows | 8760 |
| Grid cells | 186 |

The continuous search evaluated the 2015 objective 12 times; the fitted
value is $\alpha = 1.076\times 10^{-6}$ $\mathrm{m^2/s}$, with a 2015 MAE at
100 cm of $0.112$ K.

## Unseen years 2016-2025

With the fitted diffusivity held fixed, the model predicts the held-out years
without using any of their 20, 50 or 100 cm data. The overall metrics for the
10 unseen years are:

<!-- table:soil_unseen -->

| Depth | MAE (K) | Bias (K) | Max abs (K) |
| --- | --- | --- | --- |
| 20 cm | 0.138 | 0.063 | 3.24 |
| 50 cm | 0.212 | 0.165 | 3.48 |
| 100 cm | 0.238 | 0.214 | 1.76 |

The model is slightly warm on average at every depth: the bias is $+0.063$ K
at 20 cm, $+0.165$ K at 50 cm and $+0.214$ K at 100 cm. The full per-year
breakdown is:

<!-- table:soil_yearly -->

| Year | Depth | MAE (K) | Bias (K) | Max abs (K) |
| --- | --- | --- | --- | --- |
| 2016 | 20 cm | 0.139 | 0.065 | 3.01 |
| 2016 | 50 cm | 0.197 | 0.157 | 1.24 |
| 2016 | 100 cm | 0.211 | 0.198 | 0.57 |
| 2017 | 20 cm | 0.134 | 0.071 | 2.88 |
| 2017 | 50 cm | 0.200 | 0.133 | 2.54 |
| 2017 | 100 cm | 0.153 | 0.115 | 1.02 |
| 2018 | 20 cm | 0.151 | 0.057 | 3.04 |
| 2018 | 50 cm | 0.261 | 0.147 | 3.48 |
| 2018 | 100 cm | 0.284 | 0.189 | 1.76 |
| 2019 | 20 cm | 0.181 | 0.128 | 1.95 |
| 2019 | 50 cm | 0.273 | 0.245 | 1.18 |
| 2019 | 100 cm | 0.294 | 0.275 | 0.74 |
| 2020 | 20 cm | 0.151 | 0.116 | 2.23 |
| 2020 | 50 cm | 0.237 | 0.233 | 0.92 |
| 2020 | 100 cm | 0.286 | 0.285 | 0.81 |
| 2021 | 20 cm | 0.110 | 0.052 | 3.24 |
| 2021 | 50 cm | 0.173 | 0.142 | 1.42 |
| 2021 | 100 cm | 0.172 | 0.163 | 0.68 |
| 2022 | 20 cm | 0.117 | 0.034 | 2.35 |
| 2022 | 50 cm | 0.189 | 0.144 | 1.68 |
| 2022 | 100 cm | 0.239 | 0.218 | 0.70 |
| 2023 | 20 cm | 0.124 | 0.046 | 3.14 |
| 2023 | 50 cm | 0.193 | 0.155 | 1.42 |
| 2023 | 100 cm | 0.244 | 0.239 | 0.61 |
| 2024 | 20 cm | 0.129 | 0.046 | 3.12 |
| 2024 | 50 cm | 0.214 | 0.161 | 2.27 |
| 2024 | 100 cm | 0.250 | 0.235 | 0.85 |
| 2025 | 20 cm | 0.147 | 0.013 | 2.81 |
| 2025 | 50 cm | 0.185 | 0.130 | 1.31 |
| 2025 | 100 cm | 0.242 | 0.221 | 0.80 |

The bias does not vanish in any single year and is larger at 50 and 100 cm
than at 20 cm. Possible causes are seasonal changes in soil moisture and
therefore conductivity, freezing and thawing in winter, and a change or
drift in the sensor record over the 14 years; these data do not separate
them, so no single cause is claimed. The largest absolute errors at 20 and
50 cm occur mainly from December to April (winter events up to $3.2$ K and
$3.5$ K), while the monthly mean error at 50 and 100 cm peaks in late summer
and autumn, reaching $0.33$ K and $0.45$ K in September.

![Measured and modelled Potsdam soil temperature](img/soil_temperature.png)

## Skill against baselines

All baselines are fitted on 2012-2015 and tested on the same unseen rows.
The first two are weak calendar-only opponents: the **day-of-year** baseline
is the mean measured temperature at each depth and day of year, and the
**annual harmonic** baseline fits $c + a\cos(\omega t) + b\sin(\omega t)$
by least squares at each depth. Neither uses the measured 5 cm temperature
of the test years, whereas the heat equation does.

A fairer baseline sees the same measured 5 cm series of the same years. It
forms a causal **exponential running mean** of the 5 cm series, with its own
fitted time constant at each depth, and maps it to the target depth with a
fitted linear offset and gain; time constant and map are fitted on 2012-2015
only. This baseline has nine fitted parameters across the three depths
(a time constant, a gain and an offset for each), while the heat equation uses
one diffusivity for all depths. The skill score is
$1 - \mathrm{MAE}_{\mathrm{model}} / \mathrm{MAE}_{\mathrm{baseline}}$,
so positive values mean the physics model has smaller MAE.

<!-- table:soil_baselines -->

| Depth | Model MAE (K) | Day-of-year MAE (K) | Skill vs day-of-year | Annual harmonic MAE (K) | Skill vs harmonic | EMA MAE (K) | Skill vs EMA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 cm | 0.138 | 2.493 | 0.945 | 2.317 | 0.940 | 0.496 | 0.721 |
| 50 cm | 0.212 | 1.716 | 0.876 | 1.616 | 0.869 | 0.555 | 0.617 |
| 100 cm | 0.238 | 1.143 | 0.792 | 1.112 | 0.786 | 0.336 | 0.294 |

The model has much smaller MAE than the two calendar-only baselines at all
three depths. The gain is largest at 20 cm (skill $0.945$ against day-of-year
and $0.940$ against the annual harmonic) and smallest at 100 cm ($0.792$ and
$0.786$). Against the fairer exponential-running-mean baseline the
gain is much smaller, especially at 100 cm: the EMA baseline reaches $0.496$,
$0.555$ and $0.336$ K at 20, 50 and 100 cm, so the heat-equation skills are
$0.721$, $0.617$ and $0.294$. Its fitted time constants are $0.35$, $4.54$ and
$15.75$ days; the heat equation has the smaller error at every depth and
needs one diffusivity instead of nine numbers.

## Two independent annual-wave estimates

Fitting one annual harmonic at 5 cm and 100 cm on 2012-2015 gives the two
independent diffusivity estimates below. The amplitude ratio uses the decay
$A_{100}/A_5 = e^{-\Delta z/d}$; the phase difference uses the lag
$\Delta\phi = \Delta z/d$ and $\alpha = \omega d^2/2$.

<!-- table:soil_annual_wave -->

| Estimate | Value (m^2/s) | Difference from fitted fit (%) |
| --- | --- | --- |
| Amplitude ratio, 5 to 100 cm | 1.044e-06 | -3.0 |
| Phase lag, 5 to 100 cm | 1.103e-06 | +2.5 |
| Fitted on 2015 at 100 cm | 1.076e-06 | 0.0 |

Both independent estimates lie within about 3 % of the fitted finite-volume
value, which is a useful cross-check: the fitted value is not an artefact of
the grid or the spin-up. The small differences are expected because a real
soil is not a perfectly homogeneous half-space with constant diffusivity all
year.

## Bottom boundary, time step and timestamp shift

Halving the Crank-Nicolson time step from 1 h to 0.5 h changes the unseen
temperatures by at most $0.087$ K at 20 cm, $0.008$ K at 50 cm and
$0.0007$ K at 100 cm; the corresponding MAE changes are at most $0.005$ K,
$0.001$ K and $0.0001$ K. This time-step error is small compared with the
model biases, so the 1 h step is adequate.

<!-- table:soil_bottom -->

| Depth | 10 m vs 15 m max diff (K) | 20 m vs 15 m max diff (K) |
| --- | --- | --- |
| 20 cm | 0.0085 | 0.0025 |
| 50 cm | 0.0254 | 0.0074 |
| 100 cm | 0.0537 | 0.0155 |

<!-- table:soil_timestamp -->

| Shift (h) | MAE 20 cm (K) | MAE 50 cm (K) | MAE 100 cm (K) |
| --- | --- | --- | --- |
| -1 | 0.3496 | 0.2176 | 0.2376 |
| 0 | 0.1382 | 0.2123 | 0.2376 |
| 1 | 0.3114 | 0.2244 | 0.2378 |

A common one-hour shift of all depths and the time axis cancels exactly
because the file uses one convention for every series. The table shifts only
the 5 cm driver relative to the deeper targets: the 100 cm MAE is unchanged
to four decimal places (0.2376 K) because the annual wave dominates at 1 m,
while at 20 cm the diurnal wave is visible and the MAE rises from $0.138$ K
to about $0.31$--$0.35$ K. The test therefore shows that the series are
aligned with each other; it does not fix whether the DWD stamp is the start
or the end of the hour.

## What a fixed ground temperature is worth

For practising engineers the same measured 100 cm record can be used as the
undisturbed ground temperature at burial depth for the illustrative cable of
`07_loading_in_time.md`. The steady allowable current at a maximum conductor
temperature of 90 °C is

$$
I_{\mathrm{allow}}(T_g) = \sqrt{\frac{90 - T_g}{R_{90}\thinspace S}},
$$

with $R_{90} = R_{20}[1+\alpha(90-20)] = 5.496\times 10^{-5}$ $\Omega$/m and
total thermal resistance $S = 1.135146$ K m/W at soil resistivity
1.0 K m/W. As a single fixed **summer** ground temperature we use the mean
measured July-August 100 cm temperature over 2016-2025, 21.31 °C, giving a
fixed rating of $1049$ A. That fixed value is taken from the same 2016-2025
data, so the comparison is in-sample and favourable to the fixed rating.
Comparing it hour by hour with the measured temperature over the 87663
complete hours of 2016-2025 gives:

<!-- table:ground_headroom -->

| Quantity | Value |
| --- | --- |
| Fixed summer ground temperature (°C) | 21.31 |
| Fixed summer rating (A) | 1049.3 |
| Hourly mean allowable current (A) | 1115.6 |
| Hourly minimum allowable current (A) | 1019.2 |
| Hourly maximum allowable current (A) | 1192.4 |
| Mean gain in allowable current (%) | 6.32 |
| Mean gain in I^2, permissible heat (% of fixed I^2 h) | 13.25 |
| Non-conservative hours | 8310 (9.48 %) |
| Daily mean allowable current (A) | 1115.6 |
| Non-conservative days | 352 |

The measured winter ground allows over $1190$ A while the hottest August
hours allow about $1019$ A. The hourly mean allowable current is $6.32$ %
higher than the fixed-summer rating; because heating scales as current
squared, the mean gain in $I^2$, the permissible heat, is $13.25$ % of
$I_{\mathrm{fixed}}^2$ times the number of hours. A fixed summer temperature
is not conservative for $8310$ hours ($9.48$ % of all hours), almost all of
them in June to September; those are the hours in which the actual ground is
warmer than the chosen fixed value. Daily means show the same picture: the
daily allowable current ranges from $1020$ A to $1192$ A and is below the
fixed value on $352$ days. These hour-by-hour steady ratings ignore the
thermal inertia of the cable and its surroundings.

<!-- table:ground_monthly -->

| Month | Mean ground (°C) | Mean allowable (A) | Min allowable (A) | Max allowable (A) | Daily mean allowable (A) | Hours below fixed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.07 | 1173.6 | 1158.3 | 1187.0 | 1173.6 | 0 |
| 2 | 3.86 | 1175.0 | 1153.5 | 1190.4 | 1175.0 | 0 |
| 3 | 5.32 | 1165.0 | 1142.3 | 1192.4 | 1165.0 | 0 |
| 4 | 9.71 | 1134.4 | 1105.2 | 1173.4 | 1134.4 | 0 |
| 5 | 14.51 | 1099.9 | 1057.0 | 1133.8 | 1099.9 | 0 |
| 6 | 19.51 | 1062.9 | 1030.1 | 1097.2 | 1062.9 | 864 |
| 7 | 21.10 | 1050.9 | 1024.7 | 1069.8 | 1050.9 | 2881 |
| 8 | 21.52 | 1047.7 | 1019.2 | 1071.3 | 1047.7 | 4147 |
| 9 | 18.66 | 1069.3 | 1036.3 | 1101.6 | 1069.3 | 418 |
| 10 | 13.43 | 1107.8 | 1075.1 | 1131.7 | 1107.8 | 0 |
| 11 | 8.95 | 1139.8 | 1113.1 | 1167.3 | 1139.8 | 0 |
| 12 | 5.44 | 1164.3 | 1150.0 | 1179.6 | 1164.3 | 0 |

Two common fixed ground assumptions, 15 °C and 20 °C, are also compared
with the same record:

<!-- table:ground_fixed_assumptions -->

| Fixed ground temperature (°C) | Fixed rating (A) | Mean gain in current (%) | Non-conservative hours | Non-conservative (%) |
| --- | --- | --- | --- | --- |
| 15 | 1096.5 | 1.75 | 33515 | 38.23 |
| 20 | 1059.3 | 5.32 | 16691 | 19.04 |

Both are unsafe for a large share of hours: fixing the ground at 15 °C is
non-conservative for $38.2$ % of hours and fixing it at 20 °C for $19.0$ %.

Temperature is not the only uncertainty. Soil moisture was not measured at
this station, so the soil resistivity is varied from $0.7$ to
$2.5$ K m/W around the illustrative $1.0$ K m/W, adjusting the external
bipolar part of $S$ and leaving the cable layers fixed:

<!-- table:ground_sensitivity -->

| Soil resistivity (K m/W) | Total resistance (K m/W) | Fixed rating (A) | Hourly mean (A) | Hourly min (A) | Hourly max (A) | Gain in I^2 (% of fixed I^2 h) | Hours below fixed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7 | 0.9366 | 1155.2 | 1228.2 | 1122.0 | 1312.7 | 13.25 | 8310 |
| 1 | 1.1351 | 1049.3 | 1115.6 | 1019.2 | 1192.4 | 13.25 | 8310 |
| 1.5 | 1.4661 | 923.3 | 981.7 | 896.8 | 1049.2 | 13.25 | 8310 |
| 2.5 | 2.1279 | 766.4 | 814.8 | 744.4 | 870.9 | 13.25 | 8310 |

At fixed resistivity the measured temperature changes the hourly allowable
current by a factor $1.170$ (from $1019$ to $1192$ A). Changing the soil
resistivity from $0.7$ to $2.5$ K m/W changes the fixed rating by a factor
$1.507$ (from $1155$ to $766$ A), which is larger than the whole measured
temperature range. The relative $I^2$ gain against a fixed summer value stays
$13.25$ % in every resistivity row because both currents scale with
$1/\sqrt{S}$; the absolute headroom still grows with the lower-resistivity
rating. In this dataset the resistivity choice matters more than the choice
between a fixed and a measured ground temperature. This is a temperature-only
comparison with one illustrative cable and no soil drying, thermal history,
dielectric loss or screen loss; hour-by-hour steady ratings ignore the
thermal inertia of the cable and its surroundings. It is **not a rating
method for real installations**.

## Exercises

1. For $\alpha = 5\times 10^{-7}$ $\mathrm{m^2/s}$ and an annual angular
   frequency $\omega = 1.991\times 10^{-7}$ rad/s, what is the damping depth?
2. Using the damping depth above, what is the phase lag between 5 cm and
   100 cm, and what fraction of the surface annual amplitude remains at
   100 cm?
3. A one-parameter fit on 2015 gives a 100 cm MAE of $0.112$ K, while the
   annual harmonic baseline has a 2016-2025 MAE of $1.112$ K. What is the
   skill score of the diffusion model if its unseen MAE is $0.238$ K?
4. With $R_{90} = 5.496\times 10^{-5}$ $\Omega$/m, $S = 1.135$
   K m/W and $T_g = 21.31$ °C, what is the steady allowable current at
   90 °C?
5. If the ground temperature rises by $1$ K, by about what percentage does
   the allowable current fall near the fixed summer value? Compare that
   with a $10$ % change in soil resistance.

<details>
<summary>Short answers</summary>

1. $d = \sqrt{2\alpha/\omega} = \sqrt{10^{-6}/1.991\times 10^{-7}} =
   2.24$ m.
2. Lag $= 0.95/2.24 = 0.424$ rad; amplitude fraction
   $e^{-0.95/2.24} = 0.654$.
3. $1 - 0.238/1.112 = 0.786$, about $79$ %.
4. $I = \sqrt{(90-21.31)/(5.496\times 10^{-5}\times 1.135)} = 1049$ A.
5. Near $T_g = 21.31$ °C the relative change is
   $-0.5\thinspace \Delta T/(90-T_g) \approx -0.73$ % per K. A uniform $10$ %
   change of resistance changes $I$ by $1/\sqrt{1.1} - 1 \approx -4.65$ %,
   so the resistance uncertainty is several times larger.

</details>
