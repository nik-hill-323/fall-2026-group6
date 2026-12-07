## Model zoo (`src/zoo/`)

Each domain has an 81 model zoo: 3 architectures (transformer, LSTM, Mamba) x 3 scales x 3 training distributions
x 3 seeds, every model trained for 5,000 steps on next token prediction.

| File | What it does |
|---|---|
| `train.py` | Trains one model (Othello or navigation), writes the checkpoint to `outputs/zoo/<model_id>/model.pt` and a training record (git commit, SHA 256 of the checkpoint, final loss, validation legal move rate) to `results/zoo_training/` |
| `registry.py` | Reads every training record and writes `src/docs/zoo_registry.csv` and `src/docs/zoo_admission.csv` |

### Run

    python src/zoo/train.py --arch lstm --scale small --distribution synthetic --seed 0
    python src/zoo/train.py --domain maps --arch transformer --scale small --distribution shortest_paths --seed 0
    python src/zoo/registry.py

A full zoo is trained in four slices with `src/shellscripts/train_slice.sh` (Othello) and
`maps_train_slice.sh` (navigation). The slice split is in `src/docs/zoo_slices.csv` and
`src/docs/maps_zoo_slices.csv`. Quick check with no data: `python src/zoo/train.py --synthetic 200 --steps 20 --batch 16 --device cpu`.

Model ids: `<domain>_<arch>_<scale>_<distribution>_s<seed>`, for example `othello_lstm_small_synthetic_s0`.
A model is admitted to the analysis when its validation legal move rate is at least 0.50.
