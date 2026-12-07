## Reports (`reports/`)

| Path | What it is |
|---|---|
| `Latex_report/Sample_Report.tex`, `Sample_Report.pdf` | The final capstone report (both domains, 35 pages). Build: `latexmk -pdf Sample_Report.tex` in `Latex_report/` |
| `Latex_report/references.bib` | The bibliography, shared with the paper |
| `Latex_report/fig/` | Report figures; `make_figures.py` regenerates them from `results/` |
| `proposal.md` | The project proposal, updated as the scope changed (Othello first, then navigation; interpreter dropped) |
| `preregistration.md` | The preregistration with Amendments 1 to 7; each version is a git tag (`prereg-v1` to `prereg-v1.7`) |
| `Progress_Report/Progress_Report.md` | Weekly progress reports, Weeks 1 to 15 |
| `diagrams/` | Pipeline diagrams (D1 to D4, zoo training, the unrolled LSTM), `.drawio` source and `.svg` |
| `figures/othello/`, `figures/maps/` | Result figures written by `src/analysis/hypotheses.py` and `hypotheses_maps.py` |

The research paper (course version and the 6 page IJCNN 2027 version) is in `research_paper/`.
