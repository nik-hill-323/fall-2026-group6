## Shell scripts (`src/shellscripts/`)

Download, training and scoring launchers. Run from the repo root on a GPU machine, inside `tmux` for anything long.
Every launcher skips work that is already done, so after a crash or restart you run the same command again.

| Script | What it does |
|---|---|
| `fetch_othello_data.sh` | Downloads the Othello data and the Othello GPT weights into `~/artifacts` (Hugging Face and the WTHOR archive) |
| `train_slice.sh` | Trains one Othello zoo slice (1 to 4), split by GPU hours in `src/docs/zoo_slices.csv` |
| `score_slice.sh` | Scores one Othello slice: D1 to D4 and both fragility suites; checks each checkpoint's SHA 256 against its training record first |
| `maps_train_slice.sh` | Trains one navigation slice (1 to 4) or a pilot slice (p1 to p4), `src/docs/maps_zoo_slices.csv` |
| `maps_zoo_overnight.sh` | Runs a navigation training slice unattended and uploads each checkpoint to S3 |
| `maps_score_slice.sh` | Scores one navigation slice (1 to 4) or the pilots and anchors: D1 to D4, fragility, G9; fetches each checkpoint from S3 if it is missing |
| `first_zoo_models.sh` | The first three zoo models, one per architecture (October smoke run) |
| `throughput.sh` | Measures training speed per architecture and scale ([throughput.md](../docs/throughput.md)) |

### Run

    bash src/shellscripts/fetch_othello_data.sh
    bash src/shellscripts/train_slice.sh 1 --dry_run        # prints the plan only
    bash src/shellscripts/train_slice.sh 1
    bash src/shellscripts/score_slice.sh 1
    bash src/shellscripts/maps_train_slice.sh 1
    bash src/shellscripts/maps_score_slice.sh 1

The S3 steps need AWS access to the course bucket (`aws sso login --use-device-code`); see the main README,
[Data and models](../../README.md#data-and-models).
