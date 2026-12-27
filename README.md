# Omni4D-Evolve

Benchmark and baseline code for *From Glimpses to Worlds: Online Evolving
Agentic 4D Visual Intelligence for Complex Object Interaction*.

| Method | Training | Test checkpoints |
| --- | --- | --- |
| `4dcodebench` | Fixed reconstruction agent, fresh session per scene | A0 |
| `dreamrsi` | Online exploration and replay-based policy learning | A0, A7, A15, A22 |

## Quick start

Run the following commands from the repository root with Python 3.12 and Git.
The default dataset path is `../omni4d_dataset`. For a different location,
set `OMNI4D_DATA_ROOT`.

```bash
python3.12 thirdparty/install.py
work=$(mktemp -d)
OMNI4D_CHECKPOINTS="$work" python3.12 scripts/train.py \
  --config codex omni4d dreamrsi --run "$work/run" --dry-run
```

The installer fetches [pinned dependencies](thirdparty/README.md).
The dry run checks all 62 scenes without a GPU, checkpoints or API credentials.

## Training and evaluation

[Install the runtime](docs/experiments.md#installation), [download the checkpoints](docs/experiments.md#dataset)
and set `OPENAI_BASE_URL` and `OPENAI_API_KEY`. Run generated code on an
[isolated worker](docs/experiments.md#security).

```bash
run="$PWD/outputs/dreamrsi"
python scripts/train.py --config codex omni4d dreamrsi --run "$run"
python scripts/test.py --run "$run"
python scripts/evaluate.py --run "$run"
```

Scores are saved in `$run/scores/`. See the [experiment guide](docs/experiments.md)
for the fixed baseline, evaluation metrics and output formats.
