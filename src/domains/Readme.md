## Domains (`src/domains/`)

Each domain is a world whose true state is known at every step, so every diagnostic can be checked against it.

| File | What it does |
|---|---|
| `othello.py` | 8x8 Othello rules, the three game sources (synthetic, championship, mixed), tokens, the 80/10/10 train, val and test split, and the true board at every move |
| `maps.py` | Manhattan navigation (domain id `maps`): the street map, route tokens, the true intersection at every position, the three route distributions (shortest paths, noisy shortest paths, random walks) |
| `maps_build.py` | Builds the navigation data once from Vafa et al. (2024): `export-map`, `splits`, `cache`, `manifest` |
| `maps_tasks.py` | The navigation D3 task labels and the fragility shifts, fixed from the data before any model existed |
| `maps_edges.csv`, `maps_coordinates.csv` | The committed map (from `export-map`); everything later reads the map from these |
| `maps_data_manifest.json` | SHA 256, counts and code commit of every navigation data file |
| `maps_rare_intersections.json` | Intersections used by the rare intersection fragility shift |

### Run

Othello needs the data from `bash src/shellscripts/fetch_othello_data.sh`; `othello.py` is imported by the
other scripts and has no command of its own.

Navigation, once (needs Vafa's data, see the main README, [Data and models](../../README.md#data-and-models)):

    python src/domains/maps_build.py splits
    python src/domains/maps_build.py cache
    python src/domains/maps_build.py manifest
    python src/domains/maps_tasks.py

`export-map` is not needed again: its two output files are committed. Outputs go to `~/artifacts/maps`
(`WMC_MAPS_DATA`). Design: [src/docs/navigation_design.md](../docs/navigation_design.md).
