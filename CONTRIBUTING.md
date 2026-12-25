# Contributing

Thank you for considering a contribution.

1. Create a virtual environment with Python 3.10 or newer.
2. Install in editable mode: `pip install -e ".[dev]"`.
3. Run `ruff check .`, `pytest -q` and `python tools/check_readme.py` before
   opening a pull request.
4. Keep public text in English, use SI units, and do not add unverified claims
   or numbers.
5. For result files or figures, run the example script so that JSON, CSV and
   PNG files are generated from code rather than edited by hand.
6. Do not alter files under `data/raw/`; document sources, dates and licences
   in `data/README.md` when data change.
7. Add tests for new behaviour and compare numerical methods against analytic
   references or measurements where one exists.

Please open an issue before a large change so that the scope can be discussed.
