## Fragility suites (`src/fragility/`)

The outcome of H3: how much a model's legal move rate drops on shifted tasks. Relative fragility is the mean drop
over the shifts divided by the model's in distribution legal rate. Every suite was frozen with a git tag before any
diagnostic was related to it.

| File | Suite | Tag | Results |
|---|---|---|---|
| `othello.py` | Othello version 1 (kept as a secondary outcome) | `fragility-v1`, `othello-fragility-v1` | `results/fragility/` |
| `othello_v2.py` | Othello version 2, the H3 outcome (Amendment 3): five shifts against the test games plus four detour shifts against the undisturbed self play run | `fragility-v2` | `results/fragility_v2/` |
| `maps.py` | Navigation (Amendment 5, G8) | `maps-fragility-v1` | `results/fragility_maps/` |

Protocols: [fragility_suite.md](../docs/fragility_suite.md) and
[maps_fragility_suite.md](../docs/maps_fragility_suite.md).

### Run on one model

    python src/fragility/othello_v2.py --model outputs/zoo/othello_lstm_small_synthetic_s0/model.pt --arch lstm --scale small --train_distribution synthetic --seed 0
    python src/fragility/maps.py --models maps_transformer_small_shortest_paths_s0 --save

The slice launchers run these for every model.
