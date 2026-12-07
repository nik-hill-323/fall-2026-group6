## Diagnostics (`src/diagnostics/`)

The four diagnostic families, our implementations, each scored so that higher means more world model like.
The same code scores Othello and navigation models; every model is loaded through one interface.

| Diagnostic | File | Question it asks | Protocol |
|---|---|---|---|
| D1 next token validity | `d1/next_token.py` | Are the model's top next tokens legal? | [d1_next_token_validity.md](../docs/d1_next_token_validity.md) |
| D2 state equivalence | `d2/state_equiv.py` | Do histories that reach the same state get the same next token behavior, and different states different behavior? (Vafa et al. 2024) | [d2_state_equivalence.md](../docs/d2_state_equivalence.md) |
| D3 inductive bias probe | `d3/inductive_bias.py` | Does the trained model learn new state based tasks better than a random weight copy? (Vafa et al. 2025) | [d3_inductive_bias_probe.md](../docs/d3_inductive_bias_probe.md) |
| D4 representation probe | `d4/representation_probe.py` | Can a probe read the true state from the activations, above a control task, and does editing it change the output? | [d4_representation_probe.md](../docs/d4_representation_probe.md) |

Shared code:

* `interface.py`: `ZooModel`, one wrapper with `logits()` and `activations()` for transformers, LSTMs, Mamba and the
  published anchors. See [diagnostic_interface.md](../docs/diagnostic_interface.md).
* `navigation.py`: what every navigation scorer shares (routes, legal turns, batching).
* `interface_check.py`: end to end check of the interface on real models (needs data and weights).

Reproduction gates (run before any zoo model was scored):

* `d4/reproduce_nanda_probe.py`: the Othello GPT linear probe against Nanda et al. (2023). Results in
  [d4_reproduction.md](../docs/d4_reproduction.md).
* `maps_reproduce_vafa.py`: Vafa et al. (2024), Table 1, on their three released navigation models. Results in
  `results/reproduction/maps/` and [navigation_reproduction.md](../docs/navigation_reproduction.md).

Toys that show each idea on a tiny example: `d2/toy_check.py`, `d3/toy_probe.py`, `d4/toy_probe.py`.

### Run one diagnostic on one model

Needs the data and the checkpoint (main README, [Data and models](../../README.md#data-and-models)):

    python src/diagnostics/d1/next_token.py --models othello_lstm_small_synthetic_s0 --save
    python src/diagnostics/d2/state_equiv.py --models othello_lstm_small_synthetic_s0 --save
    python src/diagnostics/d3/inductive_bias.py --models othello_lstm_small_synthetic_s0 --save
    python src/diagnostics/d4/representation_probe.py --models othello_lstm_small_synthetic_s0 --save

The same commands take navigation ids (`maps_...`) and the anchors (`othello_gpt_synthetic`,
`othello_gpt_championship`, `maps_vafa_*`). Without `--save` the score is printed and nothing is written. With
`--save` the result goes to `results/D1_next_token/`, `results/D2_state_equiv/`, `results/D3_inductive_bias/` or
`results/D4_probing/`, one JSON per model. A whole slice is scored with `src/shellscripts/score_slice.sh` (Othello)
or `maps_score_slice.sh` (navigation).

Diagrams of each pipeline: `reports/diagrams/d1_*` to `d4_*` (.drawio and .svg).
