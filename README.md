<h1 align="center">From Glimpses to Worlds:<br>Online Evolving Agentic 4D Visual Intelligence for Complex Object Interaction</h1>

<p align="center">
  <a href="#setup">Setup</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="#run-the-baselines">Run the baselines</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

Can a coding agent learn from reconstructing one scene and use that experience to reconstruct the next? **Omni4D-Evolve** tests this across 62 videos of object interactions. Given a single camera view, the agent writes a program that reconstructs the scene and its motion over time.

The agent processes 22 training videos in sequence. We freeze its policy at four points and evaluate each checkpoint on the same 40 held-out videos. This lets us measure whether gains on new scenes persist as the agent learns.

This repository contains the benchmark and two baselines. The paper also introduces EAGER4D, whose implementation is not included here.

| Baseline | What carries over between videos | Test checkpoints |
| --- | --- | --- |
| [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) | Nothing. Each scene starts with a fresh session. | A0 |
| [Dream-RSI](https://github.com/google-research/dream-rsi) | The updated exploration policy and training history | A0, A7, A15, A22 |

## Setup

### Clone the repository

```bash
git clone https://github.com/heyuting395-design/Omni4D.git
cd Omni4D
```

Use Python 3.12 and Git. Run all commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python thirdparty/install.py
```

The installer fetches the [pinned source revisions](thirdparty/sources.toml). For offline installation, see [thirdparty/README.md](thirdparty/README.md). To check the dataset without a GPU or API credentials, skip to [Dataset](#dataset).

### Build the container images

The default `codex` profile requires an NVIDIA GPU, Docker and the NVIDIA Container Toolkit. Dream-RSI also runs the Codex CLI on the host for policy updates and history summaries.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130

docker build -f thirdparty/4dcodebench/harness/base/Dockerfile \
  -t 4dcb/sim-base:dev thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/agent/Dockerfile \
  -t omni4d/agent:4dcodebench thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/scorer/Dockerfile \
  -t omni4d/scorer:4dcodebench thirdparty/4dcodebench
```

## Dataset

Place `omni4d_dataset/` alongside `Omni4D/`. To use another location, set `OMNI4D_DATA_ROOT` to the dataset directory.

```text
omni4d_dataset/
├── manifests/
│   ├── catalog.json
│   └── split.json
├── 1/
│   ├── 8.mp4
│   └── annotations/8/
│       ├── dynamic_mask.npz
│       └── qa.json
├── 2/
└── 3/
```

Each video has a binary mask of moving regions and questions tied to specific frame intervals. The [catalog](manifests/catalog.json) lists the scene descriptions and file hashes. The [split](manifests/split.json) gives the training order and test IDs.

| Category | Training | Test |
| --- | ---: | ---: |
| Motion | 7 | 21 |
| Spatial | 8 | 14 |
| Perceptual | 7 | 5 |

Check the split and file hashes before downloading model weights. The dry run should report 22 training videos, 40 test videos and zero model calls.

```bash
work=$(mktemp -d)
OMNI4D_CHECKPOINTS="$work" python scripts/train.py \
  --config codex omni4d dreamrsi --run "$work/run" --dry-run
```

### Download scoring checkpoints

The scorer uses the 4DCodeBench checkpoints and an I3D detector for Fréchet Video Distance (FVD). Some weights require access from the model provider.

```bash
export OMNI4D_CHECKPOINTS="$PWD/checkpoints"
bash thirdparty/4dcodebench/scripts/download_checkpoints.sh "$OMNI4D_CHECKPOINTS"
mkdir -p "$OMNI4D_CHECKPOINTS/i3d"
curl -L --fail 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1' \
  -o "$OMNI4D_CHECKPOINTS/i3d/i3d_torchscript.pt"
```

## Run the baselines

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the environment. Check the model ID in [codex.toml](configs/model/codex.toml) before starting. Use an isolated machine for generated code. Agent runs send data to the configured provider and may incur charges.

The three arguments to `--config` select the model, dataset and baseline. Use a separate run directory for each experiment. The first command saves the configuration and task order in `protocol.json`.

### 4DCodeBench

The fixed baseline uses one candidate per video. The training command saves the initial policy A0 without updating it.

```bash
run="$PWD/outputs/4dcodebench"
python scripts/train.py --config codex omni4d 4dcodebench --run "$run"
python scripts/test.py --run "$run"
```

### Dream-RSI

Dream-RSI explores up to three candidates per video. After each training video, it adds the trace to its replay pool and updates the policy. A7, for example, is the policy after seven training videos.

```bash
run="$PWD/outputs/dreamrsi"
python scripts/train.py --config codex omni4d dreamrsi --run "$run"
python scripts/test.py --run "$run"
```

## Evaluation

`test.py` scores each reconstruction and computes FVD across the 40 test videos at each checkpoint. To regenerate reports from an existing run using cached features, run:

```bash
python scripts/evaluate.py --run "$run"
```

The scorer writes results to `$run/scores/`.

| File | Contents |
| --- | --- |
| `reconstruction.csv` | Per-scene reconstruction metrics, including Dynamic IoU |
| `paired_gains.csv` | Changes from A0 on the same test scenes |
| `fvd.json` | FVD by checkpoint and detector details |
| `paper_rsi.csv` | Terminal advantage, average advantage, plasticity and stability across all four checkpoints |
| `cost_summary.csv` | Costs across candidates and stages |

**Video QA** is optional. Before creating a run, set `enabled = true` under `[model.judge]` in [codex.toml](configs/model/codex.toml), choose a vision model and set `JUDGE_BASE_URL` and `JUDGE_API_KEY`. The judge receives the question and reconstructed frames from the annotated interval. Of 415 questions, 106 training and 193 test questions have scored Yes/No answers.

## Repository layout

```text
configs/              Model, dataset and baseline profiles
manifests/            Scene catalog and ordered split
scripts/              Training, testing and evaluation entry points
src/methods/          Baseline adapters
src/reconstruction/   Agent sessions and reconstruction budgets
src/evaluation/       Scoring, checkpoint comparisons and reports
thirdparty/           Dependency installer and pinned revisions
```
