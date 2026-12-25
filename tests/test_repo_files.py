import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pdelab import data

ROOT = Path(__file__).resolve().parents[1]


def test_required_repository_files_exist():
    required = [
        "pyproject.toml",
        "LICENSE",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        "README.md",
        "data/README.md",
        "data/raw/sandbox_measurements.csv",
        "data/raw/potsdam_soil_temperature_2012_2025.csv.gz",
        "docs/00_basics.md",
        "docs/01_elliptic.md",
        "docs/02_parabolic.md",
        "docs/03_hyperbolic.md",
        "docs/04_beams_plates_green.md",
        "docs/05_buried_cable.md",
        "docs/06_real_ground.md",
        "docs/07_loading_in_time.md",
        "docs/08_when_it_becomes_nonlinear.md",
        "docs/data.md",
        "docs/api.md",
        "docs/img/sandbox_temperature.png",
        "docs/img/convergence.png",
        "docs/img/string_gibbs.png",
        "docs/img/parabolic_stability.png",
        "docs/img/membrane_modes.png",
        "docs/img/cable_field.png",
        "docs/img/soil_temperature.png",
        "docs/img/cable_transient.png",
        "docs/img/runaway_drying.png",
        "docs/img/ground_temperature_rating.png",
        "setup.py",
        "MANIFEST.in",
        "tools/check_readme.py",
        "examples/example_elliptic.py",
        "examples/example_parabolic.py",
        "examples/example_hyperbolic.py",
        "examples/example_beams_green.py",
        "examples/example_cable.py",
        "examples/example_convergence.py",
        "examples/example_soil.py",
        "examples/example_cable_transient.py",
        "examples/example_runaway.py",
        "examples/example_ground_temperature.py",
        "src/pdelab/__init__.py",
        "src/pdelab/elliptic.py",
        "src/pdelab/parabolic.py",
        "src/pdelab/hyperbolic.py",
        "src/pdelab/beams.py",
        "src/pdelab/green.py",
        "src/pdelab/cable.py",
        "src/pdelab/soil.py",
        "src/pdelab/cable_transient.py",
        "src/pdelab/runaway.py",
        "src/pdelab/ground_rating.py",
        "src/pdelab/data.py",
        "results/convergence.json",
        "results/cable_results.json",
        "results/sandbox_predictions.csv",
        "results/elliptic_results.json",
        "results/parabolic_results.json",
        "results/hyperbolic_results.json",
        "results/beams_green_results.json",
        "results/soil_results.json",
        "results/cable_transient_results.json",
        "results/runaway_results.json",
        "results/ground_rating_results.json",
    ]
    for rel in required:
        assert (ROOT / rel).exists(), rel


def test_license_and_citation_metadata():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Kürşat Deniz" in license_text
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for token in [
        "cff-version: 1.2.0",
        "title: pde-lab",
        "family-names: Deniz",
        "given-names: Kürşat",
        "version: 0.1.0",
        "date-released: 2026-12-25",
        "repository-code: https://github.com/Kursat6155/pde-lab",
    ]:
        assert token in citation
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "0.1.0 - 2026-12-25" in changelog


def test_no_email_addresses_or_local_user_paths_in_public_files():
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    public_root_md = {"CHANGELOG.md", "CONTRIBUTING.md", "README.md"}
    extensions = {".md", ".py", ".toml", ".yml", ".yaml", ".cff", ".txt"}
    email_pattern = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    local_path_pattern = re.compile(r"/Users/[A-Za-z0-9_.-]+")
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in extensions:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.parent == ROOT and path.suffix == ".md" and path.name not in public_root_md:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not email_pattern.search(text), f"email address in {path}"
        assert not local_path_pattern.search(text), f"local user path in {path}"


def test_results_files_exist_and_parse():
    results = ROOT / "results"
    cable = json.loads((results / "cable_results.json").read_text(encoding="utf-8"))
    assert cable["data_summary"]["use_rows"] == 30
    assert cable["cases"]["insulated"]["40"]["mae"] > 30.0
    assert cable["cases"]["sides_ambient"]["40"]["mae"] < 5.0
    assert cable["cable"]["exact"] < cable["cable"]["numerical"]
    conv = json.loads((results / "convergence.json").read_text(encoding="utf-8"))
    entries = conv["entries"]
    assert len(entries) == 18
    assert all("h" in item and "error" in item for item in entries)
    flagged = [
        item for item in entries
        if item.get("order_fit", True) and item["below_expected"]
    ]
    assert len(flagged) == 1
    assert flagged[0]["name"] == "green_line_source_exponential_integral"
    assert flagged[0]["note"]
    assert all(
        not item["note"] for item in entries
        if item.get("order_fit", True) and not item["below_expected"]
    )
    by_name = {item["name"]: item for item in entries}
    assert by_name["elliptic_laplace_rectangle_fourier"]["below_expected"] is False
    assert by_name["parabolic_2d_mode_crank_nicolson"]["below_expected"] is False
    for name in ("sandbox_grid_refinement",
                 "cable_layered_steady_resistance",
                 "runaway_conductor_resistance_pde"):
        item = by_name[name]
        assert item["order_fit"] is False
        assert item["expected_order"] is None
        assert item["remaining_uncertainty"] > 0.0
        assert "difference to the finest grid" in item["note"]
    hyper = json.loads((results / "hyperbolic_results.json").read_text(encoding="utf-8"))
    assert hyper["plucked_string"]["gibbs_limit_fraction"] == pytest.approx(
        0.089489872, abs=1e-8
    )
    assert len((results / "sandbox_predictions.csv").read_text().splitlines()) == 35
    for name in ("elliptic_results.json", "parabolic_results.json",
                 "beams_green_results.json", "soil_results.json",
                 "cable_transient_results.json", "runaway_results.json",
                 "ground_rating_results.json"):
        json.loads((results / name).read_text(encoding="utf-8"))
    soil = json.loads((results / "soil_results.json").read_text(encoding="utf-8"))
    assert soil["data"]["raw_rows"] == 122727
    assert soil["data"]["inserted_rows"] == 9
    trans = json.loads((results / "cable_transient_results.json").read_text(encoding="utf-8"))
    assert trans["line_source_verification"]["max_relative_error"] < 0.02
    assert trans["daily_cycle"]["superposition_check"][
        "max_abs_difference_k_m_per_w"
    ] < 1e-10
    run = json.loads((results / "runaway_results.json").read_text(encoding="utf-8"))
    assert run["drying"]["hysteresis_modelled"] is False
    ground = json.loads((results / "ground_rating_results.json").read_text(encoding="utf-8"))
    assert "not a rating method" in ground["disclaimer"]


def test_check_readme_script_passes():
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_readme.py")],
        cwd=ROOT,
        check=True,
    )


def test_public_wording_is_release_ready():
    forbidden = (
        ["Stage " + letter for letter in "ABC"]
        + ["stage " + letter for letter in "abc"]
        + ["wor" + "ker", "super" + "visor", "br" + "ief", "\\o" + "peratorname"]
    )
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for rel_root in ("README.md", "docs", "src", "examples", "tools", "tests"):
        target = ROOT / rel_root
        paths = [target] if target.is_file() else sorted(target.rglob("*"))
        for path in paths:
            if not path.is_file() or path.suffix not in {".md", ".py"}:
                continue
            if any(part in skip_dirs for part in path.parts):
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for term in forbidden:
                assert term not in text, (term, path)


def test_pyproject_metadata_and_packaged_data():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for token in [
        'name = "pde-lab"',
        'version = "0.1.0"',
        'readme = "README.md"',
        'dev = ["pytest", "ruff"]',
        "line-length = 100",
        'requires-python = ">=3.10"',
    ]:
        assert token in text, token
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert '_data' in setup_text and "sandbox_measurements.csv" not in setup_text
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "data/raw/*" in manifest
    assert data.DATA_DIR.exists()
    rows = data.load_sandbox_measurements()
    assert rows and rows[0]["sensor"] == "T01"
    for figure in (ROOT / "docs" / "img").glob("*.png"):
        assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

