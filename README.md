# Omni4D-Evolve

Benchmark and baseline code for *From Glimpses to Worlds: Online Evolving
Agentic 4D Visual Intelligence for Complex Object Interaction*.

| Method | Training | Test checkpoints |
| --- | --- | --- |
| `4dcodebench` | Fixed reconstruction agent, fresh session per scene | A0 |
| `dreamrsi` | Online exploration and replay-based policy learning | A0, A7, A15, A22 |

The English edition contains 62 scenes (22 training, 40 test) and 299 scored
Yes/No questions. Place `omni4d_dataset/` beside `Omni4D/`, or set
`OMNI4D_DATA_ROOT` to the dataset directory.

## Quick start

From the repository root, use Python 3.12 and Git to verify the dataset and
prepare a temporary run. No GPU, model weights or API key is required.

```bash
python3.12 thirdparty/install.py
work=$(mktemp -d)
OMNI4D_CHECKPOINTS="$work" python3.12 scripts/train.py \
  --config codex omni4d dreamrsi --run "$work/run" --dry-run
```

Expect 62 tasks and zero model calls. The installer downloads
[pinned dependencies](thirdparty/README.md).

## Run an experiment

Follow the [installation guide](docs/experiments.md#installation) and
[checkpoint instructions](docs/experiments.md#dataset). Set `OPENAI_BASE_URL`
and `OPENAI_API_KEY` in the environment. Live runs execute generated code
and may incur API charges. Use an [isolated worker](docs/experiments.md#security).

```bash
run="$PWD/outputs/dreamrsi"
python scripts/train.py --config codex omni4d dreamrsi --run "$run"
python scripts/test.py --run "$run"
python scripts/evaluate.py --run "$run"
```

Results are written to `$run/scores/`. See the experiment guide for
[baseline options](docs/experiments.md#training-and-testing),
[metrics](docs/experiments.md#evaluation), [outputs](docs/experiments.md#outputs)
and [citation and usage terms](docs/experiments.md#citation-and-release-scope).
