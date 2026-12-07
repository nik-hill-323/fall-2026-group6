## Analysis (`src/analysis/`)

Every script here reads only committed result files, so it runs anywhere from the repo alone, with no GPU and no
downloads (except `sequence_othello.py` and `whole_route_maps.py`, which score models).

### Preregistered (H1 to H3, as `reports/preregistration.md` fixes them)

| Script | What it computes | Writes |
|---|---|---|
| `hypotheses.py` | Othello H1 (Kendall W raw and with competence controlled), H2 (disagreement by architecture, scale, data), H3 (which diagnostic predicts relative fragility), with the configuration bootstrap | `results/analysis/othello/` and the figures in `reports/figures/othello/` |
| `hypotheses_maps.py` | The same on navigation, plus the training distribution control (G10) and the anchor table | `results/analysis/maps/` and `reports/figures/maps/` |
| `whole_route_maps.py` | Navigation whole route measure G9 (teacher forced and free play), scores models | `results/whole_route_maps/` |

### Exploratory (labelled exploratory everywhere they are reported)

| Script | What it computes | Writes |
|---|---|---|
| `exploratory_othello.py` | Othello follow ups: the D4 link within each training distribution, descriptives | `results/analysis/othello/exploratory.json`, `descriptives.csv` |
| `sequence_othello.py` | Othello whole game measures (version sequence-v3), scores models | `results/exploratory/sequence/`, `results/analysis/othello/sequence*.{csv,json}` |
| `exploratory_review.py` | The checks of Dr. Jafari's review (Dec 2026): chance level of W, seed repeatability, H3 with architecture, H3 without detours, probe limits | `results/analysis/exploratory_review.json` |

### Reports written from results

* `results_maps_report.py`: writes `results/analysis/maps/RESULTS.md` and the paper's navigation section
  `results/analysis/maps/paper_navigation.tex`. Every number is read from the result files; edit the wording here,
  never in the output files.

### Run (seconds to minutes, CPU)

    python src/analysis/hypotheses.py --domain othello
    python src/analysis/hypotheses_maps.py
    python src/analysis/results_maps_report.py
    python src/analysis/exploratory_othello.py
    python src/analysis/exploratory_review.py

Each run on an unchanged repo reproduces the committed files exactly. Results in words:
[Othello RESULTS.md](../../results/analysis/othello/RESULTS.md),
[navigation RESULTS.md](../../results/analysis/maps/RESULTS.md).
