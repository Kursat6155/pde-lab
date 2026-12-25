# Data

The repository contains two packaged data files: steady temperatures
measured in a sand box with three electric heaters, and hourly soil
temperatures at the DWD Potsdam station.

## Sand box measurements

`raw/sandbox_measurements.csv` is a transcription of Tables 1 to 3 of
P. Ocłoń, J. Pobędza, P. Walczak, P. Cisek and A. Vallati, "Experimental
Validation of a Heat Transfer Model in Underground Power Cable Systems",
*Energies* 13(7), 1747, 2020, https://doi.org/10.3390/en13071747, published
under the CC BY 4.0 licence. The transcription changes units and layout and
adds the `use` and `note` columns; the measured numbers are not altered.
The raw file is packaged inside the Python distribution, so the data loader
works after `pip install git+https://github.com/Kursat6155/pde-lab`.

Sensor T25 is left out because the published table gives no coordinates for
it. The published figures also show a $1.56$ m wide box, $0.80$ m long
heaters with a $0.578$ m winding and a $1.06$ m axial depth, while the
stated inputs are a $1.53$ m width and heaters at $x = 0.45$, $0.75$,
$1.05$ m. The stated sand volume of $1.38$ $\mathrm{m^3}$ with the
$1.56\times 1.06$ $\mathrm{m^2}$ paper cross-section implies a fill depth
of $0.83$ m below the surface. These differences are treated as sensitivities
in `05_buried_cable.md`, not silently corrected.

### Columns and use flags

- `sensor`: thermocouple label from the paper.
- `x_mm`, `y_mm`: sensor coordinates in millimetres, $x$ from the left and
  $y$ from the bottom of the sand box.
- `ambient_c`: ambient temperature in degrees Celsius ($40$ or $3.9$).
- `measured_c`: measured steady temperature in degrees Celsius.
- `published_model_c`: value from the published model column in the paper.
- `use`: `yes` if the row enters the comparison metrics, otherwise `no`.
- `note`: transcription note.

The third measurement table contains four rows at $40$ °C whose measured
values appear to be repeated from the $3.9$ °C rows (T10, T13, T24 and T14).
Those rows are marked `use = no` and are kept in the file for transparency
rather than deleted. One $3.9$ °C row, T09, has a measured value that is very
close to T08 and about $6$ K below its neighbour T15; its note says this,
and it remains `use = yes` but is flagged in the discussion. Metrics in the
results use only rows with `use = yes`.

<!-- table:data_summary -->

| Quantity | Value |
| --- | --- |
| Total rows | 34 |
| Rows with use = yes | 30 |
| Rows with use = no | 4 |
| Used rows at 40 °C | 13 |
| Used rows at 3.9 °C | 17 |

## Potsdam soil temperature

`raw/potsdam_soil_temperature_2012_2025.csv.gz` is derived from hourly
station observations of soil temperature for Germany, station 3987 Potsdam,
published by Deutscher Wetterdienst (DWD), Climate Data Center, file
`stundenwerte_EB_03987_19510101_20251231_hist.zip`,
https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/soil_temperature/historical/ ,
under the CC BY 4.0 licence. The changes made here are: the years 2012 to
2025 were selected, the column layout and the file name were changed, and
the packaged copy is gzip-compressed CSV. Empty fields mean missing values
and were not altered.

The file contains seven columns: `time_utc` in the form `YYYYMMDDHH24`, and
`t005_c`, `t010_c`, `t020_c`, `t050_c`, `t100_c` for soil temperatures at
$5$, $10$, $20$, $50$ and $100$ cm depth in degrees Celsius. The DWD
description gives the time stamp in UTC with the format `YYYYMMDDHH24`; it
does not settle from the files whether the stamp marks the start or the end
of the hourly interval. All depths share one convention, so a common shift
cancels; `06_real_ground.md` shifts only the 5 cm driver relative to the
deeper targets to check that the series are aligned with each other rather
than guessing the absolute convention. Missing rows were reinserted onto a
complete hourly axis for the heat-equation model; the measured 5 cm driver
is linearly interpolated over its short gaps and the other depths keep `nan`
and are excluded from the metrics.

<!-- table:potsdam_data_summary -->

| Quantity | Value |
| --- | --- |
| Raw hourly rows | 122727 |
| Regular hourly rows | 122736 |
| Inserted rows for the missing hours | 9 |
| Missing 5 cm values in raw file | 11 |
| Missing 10 cm values in raw file | 11 |
| Missing 20 cm values in raw file | 8 |
| Missing 50 cm values in raw file | 0 |
| Missing 100 cm values in raw file | 0 |
| First timestamp | 2012-01-01T00:00 |
| Last timestamp | 2025-12-31T23:00 |

## Processing rules

- Units are converted from millimetres to metres only when the numerical
  model is called; the raw files keep their original units.
- The loader in `pdelab.data` returns typed floats for coordinates and
  temperatures, a boolean for `use` and the original note text. The Potsdam
  loader returns dictionaries of NumPy arrays with `time` as `datetime64[m]`
  and annual and calendar fields, without changing the raw file.
- Every reported error is model minus measured, so positive bias means the
  model is too hot. Mean absolute error, mean signed error and maximum
  absolute error are calculated on the same rows; temperature differences
  are reported in K and absolute temperatures in °C.
- The measured ambient difference compares the rise over ambient at the two
  tests for sensors that appear at both ambients. It is not a comparison of
  raw temperatures.

## Measurement uncertainty

The stated measurement uncertainties are $0.5$ K for temperature, $1$ mm for
position and $0.5$ W for heater power. The temperature uncertainty is much
smaller than the $3$ to $6$ K ambient-dependent rise shift seen in the sand
box data and much smaller than the tens of kelvin difference between
insulated and held-side boundary conditions. The heater power uncertainty
corresponds to a few percent of $20$ W per heater; the geometric and
dimensional ambiguities described above are larger. Soil temperatures are
reported to $0.1$ °C by the DWD station; no uncertainty statement for the
individual sensors is included with the public file.

## Exercises

1. How many sand box rows have `use = yes` and how many have `use = no`?
2. How many used sand box rows are at the $40$ °C ambient and how many at
   $3.9$ °C?
3. Why is sand box sensor T25 not present in the file?
4. Why are the four $40$ °C rows T10, T13, T24 and T14 marked `use = no`?
5. For T01, the measured temperatures are $58.3$ °C at $40$ °C ambient and
   $24.71$ °C at $3.9$ °C ambient. What is the measured rise difference?
6. What is the mean measured rise difference over the 13 matched sensors?
7. How many raw Potsdam hourly rows are in the packaged file, and how many
   rows are inserted when the time axis is made regular?

<details>
<summary>Short answers</summary>

1. $30$ used and $4$ unused, out of $34$ total rows.
2. $13$ at $40$ °C and $17$ at $3.9$ °C.
3. The published table gives no coordinates for T25.
4. Their measured values appear to be repeated from the $3.9$ °C rows, so
   they are kept but not used in metrics.
5. $(24.71-3.9)-(58.3-40)=20.81-18.3=2.51$ K.
6. $3.70$ K over the 13 matched sensors.
7. $122{,}727$ raw hours; the complete regular axis has $122{,}736$ hours,
   so $9$ missing hours are inserted.

</details>
