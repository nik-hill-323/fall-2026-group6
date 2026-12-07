## Tests (`src/tests/`)

The test suite for every domain, diagnostic, fragility suite and analysis. CI runs it on every pull request and on
every push to main (`.github/workflows/`), on CPU, with no data downloads.

    python -m pytest src/tests -q

One file per module, named after it (for example `test_d2_state_equiv.py` for `src/diagnostics/d2/state_equiv.py`,
`test_hypotheses_maps.py` for `src/analysis/hypotheses_maps.py`). `maps_scoring_fixtures.py` holds the small
navigation models and routes the navigation tests share. Tests that need real data or weights skip themselves when
those are missing.
