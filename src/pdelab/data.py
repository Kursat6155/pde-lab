"""Loading of the packaged sand box and Potsdam soil measurements.

All file access in the package is confined to this module.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
_SOURCE_DATA = REPO_ROOT / "data" / "raw"
if _SOURCE_DATA.is_dir():
    DATA_DIR = _SOURCE_DATA
else:
    DATA_DIR = PACKAGE_DIR / "_data" / "raw"


def load_sandbox_measurements() -> list[dict]:
    """Load the transcribed steady-state sand box measurements.

    Returns one dictionary per row with numeric coordinates and temperatures,
    a boolean ``use`` flag and the original ``note`` text.
    """
    path = DATA_DIR / "sandbox_measurements.csv"
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "sensor": row["sensor"].strip(),
                    "x_mm": float(row["x_mm"]),
                    "y_mm": float(row["y_mm"]),
                    "ambient_c": float(row["ambient_c"]),
                    "measured_c": float(row["measured_c"]),
                    "published_model_c": float(row["published_model_c"]),
                    "use": row["use"].strip().lower() == "yes",
                    "note": row["note"].strip(),
                }
            )
    return rows


def ambient_rows(rows: list[dict], ambient_c: float) -> list[dict]:
    """Rows with ``use = yes`` at the given ambient temperature."""
    return [
        row
        for row in rows
        if row["use"] and abs(row["ambient_c"] - ambient_c) < 1e-6
    ]


POTSDAM_COLUMNS = ("t005_c", "t010_c", "t020_c", "t050_c", "t100_c")


def load_potsdam_soil_temperature() -> dict[str, np.ndarray]:
    """Load hourly DWD soil temperatures at station 3987 Potsdam.

    Returns a dictionary with ``time`` as ``datetime64[m]`` (the raw UTC
    timestamp interpreted as written), integer ``year``, ``month``, ``day``,
    ``hour`` and day-of-year arrays, the five depth columns in degrees Celsius
    with ``nan`` for empty entries, and ``missing`` counts per depth.  The raw
    file is not altered.
    """
    path = DATA_DIR / "potsdam_soil_temperature_2012_2025.csv.gz"
    timestamps: list[str] = []
    values: dict[str, list[float]] = {name: [] for name in POTSDAM_COLUMNS}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stamp = row["time_utc"].strip()
            timestamps.append(stamp)
            for name in POTSDAM_COLUMNS:
                raw = row[name].strip()
                values[name].append(float(raw) if raw else float("nan"))
    years: list[int] = []
    months: list[int] = []
    days: list[int] = []
    hours: list[int] = []
    iso: list[str] = []
    for stamp in timestamps:
        year = int(stamp[0:4])
        month = int(stamp[4:6])
        day = int(stamp[6:8])
        hour = int(stamp[8:10])
        years.append(year)
        months.append(month)
        days.append(day)
        hours.append(hour)
        iso.append(f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00")
    time = np.array(iso, dtype="datetime64[m]")
    day_of_year = (
        time.astype("datetime64[D]") - time.astype("datetime64[Y]")
    ).astype("timedelta64[D]").astype(int) + 1
    result: dict[str, np.ndarray] = {
        "time": time,
        "year": np.asarray(years, dtype=np.int16),
        "month": np.asarray(months, dtype=np.int8),
        "day": np.asarray(days, dtype=np.int8),
        "hour": np.asarray(hours, dtype=np.int8),
        "day_of_year": day_of_year.astype(np.int16),
    }
    for name in POTSDAM_COLUMNS:
        arr = np.asarray(values[name], dtype=float)
        result[name] = arr
    result["missing"] = np.array(
        [int(np.isnan(result[name]).sum()) for name in POTSDAM_COLUMNS],
        dtype=int,
    )
    return result
