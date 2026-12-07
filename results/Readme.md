## Results (`results/`)

Every number in the paper, report and deck comes from a file in this folder. Nothing here is edited by hand: each
file is written by the script named below, and that script records the git commit it ran from.

### Scores, one JSON per model

| Folder | What | Written by |
|---|---|---|
| `zoo_training/` | Training record of every zoo model (both domains): config, commit, checkpoint SHA 256, loss, validation legal rate | `src/zoo/train.py` |
| `D1_next_token/` | D1 next token validity | `src/diagnostics/d1/next_token.py` |
| `D2_state_equiv/` | D2 state equivalence | `src/diagnostics/d2/state_equiv.py` |
| `D3_inductive_bias/` | D3 inductive bias probe | `src/diagnostics/d3/inductive_bias.py` |
| `D4_probing/` | D4 representation probe (probe and control accuracy, selectivity, causal check, by layer) | `src/diagnostics/d4/representation_probe.py` |
| `fragility/`, `fragility_v2/` | Othello fragility suites v1 and v2 | `src/fragility/othello.py`, `othello_v2.py` |
| `fragility_maps/` | Navigation fragility suite | `src/fragility/maps.py` |
| `whole_route_maps/` | Navigation whole route measure G9 | `src/analysis/whole_route_maps.py` |
| `exploratory/sequence/` | Othello whole game measures (exploratory) | `src/analysis/sequence_othello.py` |
| `pilot_training/`, `pilot_scoring/` | The 9 navigation pilots that fixed the training and scoring settings | `maps_train_slice.sh`, `maps_score_slice.sh` |
| `reproduction/maps/` | Reproduction of Vafa et al. (2024) on their released models | `src/diagnostics/maps_reproduce_vafa.py` |
| `prereg/` | Numbers fixed by the navigation amendments before scoring (D4 epochs, fragility pilot rule) | the scripts named inside each file |

File names are model ids (`othello_lstm_small_synthetic_s0.json`); the published anchors are `othello_gpt_*` and
`maps_vafa_*`. Every score file has `score` (higher is better), `status` (`ok`, `failed` or `skipped`, with a
reason), `details`, and `provenance` (the code commit and run details). Format: [results_schema.md](../src/docs/results_schema.md).

### Analysis

| File | What | Written by |
|---|---|---|
| `master_table.csv` | One row per Othello model with every score | `src/component/results.py` |
| `analysis/othello/` | Othello H1 to H3 (`summary.json`, `model_table.csv`, `h1_pairs.csv`, `h3.csv`), exploratory results and `RESULTS.md` | `src/analysis/hypotheses.py`, `exploratory_othello.py`, `sequence_othello.py` |
| `analysis/maps/` | Navigation H1 to H3, anchors, master table, `RESULTS.md` and the paper section `paper_navigation.tex` | `src/analysis/hypotheses_maps.py`, `results_maps_report.py` |
| `analysis/exploratory_review.json` | Exploratory checks after Dr. Jafari's review | `src/analysis/exploratory_review.py` |

Results in words: [Othello](analysis/othello/RESULTS.md) and [navigation](analysis/maps/RESULTS.md).
To rerun the analysis from these files, see [src/analysis/Readme.md](../src/analysis/Readme.md).
