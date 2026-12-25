`raw/sandbox_measurements.csv`: steady temperatures measured in a sand box with three electric heaters, transcribed from Tables 1 to 3 of
P. Ocłoń, J. Pobędza, P. Walczak, P. Cisek and A. Vallati, "Experimental Validation of a Heat Transfer Model in Underground Power Cable Systems",
Energies 13(7), 1747, 2020, https://doi.org/10.3390/en13071747, licence CC BY 4.0. Changes: units and layout, plus the `use` and `note` columns.
Sensor T25 is left out because the published table gives no coordinates for it.

`raw/potsdam_soil_temperature_2012_2025.csv.gz`: hourly soil temperatures derived from hourly station observations of soil temperature for Germany,
station 3987 Potsdam, Deutscher Wetterdienst (DWD), Climate Data Center, file `stundenwerte_EB_03987_19510101_20251231_hist.zip`,
https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/soil_temperature/historical/ , licence CC BY 4.0.
Changes: years 2012-2025 selected, column layout and file name changed, packaged as gzip-compressed CSV; empty fields mean missing values.
Columns are `time_utc` in `YYYYMMDDHH24` UTC form and temperatures at 5, 10, 20, 50 and 100 cm in degrees Celsius.
