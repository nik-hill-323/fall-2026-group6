## Code (`src/`)

All code of WM-Concord. Every file starts with a docstring that says what it does, its inputs, its outputs and how
to run it. The [code guide](docs/code_guide.md) walks through every file, the three model families and the path of
one model from data to result (Sections 1 to 7 for Othello, Section 8 for navigation).

Run everything from the repo root, with the environment from the main [README](../README.md#installation).
Data and model downloads are in the main README, section [Data and models](../README.md#data-and-models).

| Folder | What it holds | Readme |
|---|---|---|
| `domains/` | Othello and navigation: rules, data, splits, the true state at every position | [domains/Readme.md](domains/Readme.md) |
| `zoo/` | Training one zoo model, and the registry of every trained model | [zoo/Readme.md](zoo/Readme.md) |
| `component/` | Shared building blocks: the results schema and master table, the run matrix | this file, below |
| `diagnostics/` | D1 to D4, the common model interface, and the reproduction gates | [diagnostics/Readme.md](diagnostics/Readme.md) |
| `fragility/` | The fragility suites, the outcome of H3 | [fragility/Readme.md](fragility/Readme.md) |
| `analysis/` | H1 to H3, exploratory analyses, and the reports written from results | [analysis/Readme.md](analysis/Readme.md) |
| `shellscripts/` | Data download, and the training and scoring launchers | [shellscripts/Readme.md](shellscripts/Readme.md) |
| `tests/` | The test suite, run by CI on every PR | [tests/Readme.md](tests/Readme.md) |
| `docs/` | Design notes, diagnostic protocols, zoo tables and the code guide | [docs/code_guide.md](docs/code_guide.md) |

### `component/`

* `results.py`: one JSON format for every diagnostic result (higher is always better), and the master table that
  joins them. `python src/component/results.py --domain othello` rebuilds `results/master_table.csv`.
* `run_matrix.py`: writes `src/docs/models.csv` (every model to train) and `src/docs/run_matrix.csv` (every
  diagnostic run). `python src/component/run_matrix.py` regenerates both and changes nothing if they are current.

### Where results go

Every script that scores or analyses writes under `results/` (see [results/Readme.md](../results/Readme.md)).
Checkpoints and downloaded data never go into git: they live in `outputs/` and `~/artifacts/`.
