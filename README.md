<h1 align="center">From Glimpses to Worlds:<br>Online Evolving Agentic 4D Visual Intelligence for Complex Object Interaction</h1>

**Omni4D-Evolve** is a benchmark for studying how agents improve at 4D reconstruction as they encounter new scenes. It comprises 62 monocular videos of complex object interactions. From sparse observations, an agent must reconstruct the 3D scene over time, including fast motions and changes in object state that may occur between sampled frames.

To measure how well experience transfers across scenes, we update the agent’s policy over 22 training videos and evaluate it on the same 40 held-out videos before training and after 7, 15, and 22 videos.

This repository contains the benchmark and two baselines.

| Baseline | Online evolution | Test checkpoints |
| --- | --- | --- |
| [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) | Uses the initial harness (A0) for every scene. | A0 |
| [Dream-RSI](https://github.com/google-research/dream-rsi) | Updates the exploration policy by replaying recorded discovery trees. | A0, A7, A15, A22 |

## Setup

### Clone the repository

```bash
git clone https://github.com/heyuting395-design/Omni4D.git
cd Omni4D
```

### Baseline requirements

- Python 3.12 and Git
- NVIDIA GPU
- Docker with NVIDIA Container Toolkit
- Codex CLI on the host for Dream-RSI

```bash
pip install -r requirements.txt
bash scripts/setup_baselines.sh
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

After installing the baseline dependencies, run the following command to verify the dataset split and file hashes. The check requires no GPU, model weights, or API credentials.

```bash
work=$(mktemp -d)
OMNI4D_CHECKPOINTS="$work" python scripts/train.py \
  --config codex omni4d dreamrsi --run "$work/run" --dry-run
```

The expected output lists 22 training videos, 40 test videos, and zero model calls.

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

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the environment. Check the model ID in [codex.toml](configs/model/codex.toml) before starting. Agent runs send data to the configured provider and may incur charges.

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

```bash
python scripts/evaluate.py --run "$run"
```

Evaluation results are saved in `$run/scores/`.

## Metrics

### Task Metrics

We compute FVD over all 40 test videos at each checkpoint using 16 uniformly sampled frames per video. We measure Dynamic IoU and GeoPhys DINOv3 per scene.

| Metric | Evaluation target | Output key |
| --- | --- | --- |
| FVD ↓ | Video-distribution similarity | `fvd` |
| FVD (bounded utility) ↑ | Video-distribution similarity on a normalized scale | `bounded_utility` |
| Dynamic IoU ↑ | Dynamic-region alignment | `dynamic_iou` |
| GeoPhys DINOv3 ↑ | Physical plausibility | `geophys_dinov3` |

Tables 2 and 3 use the bounded utility $q = 2155.4597 / (2155.4597 + \mathrm{FVD})$.

### Evolution Metrics

We evaluate A0, A7, A15 and A22 on the same test scenes. For each of the three task scores (FVD utility, Dynamic IoU and GeoPhys DINOv3), `scores/paper_rsi.csv` reports four statistics (Eqs. 4–7).

| Metric | Symbol | Definition | Output key |
| --- | --- | --- | --- |
| Terminal Advantage ↑ | $\mathrm{Term.}$ | Gain at A22 relative to A0 | `terminal_advantage` |
| Average Advantage ↑ | $\bar{\Delta}$ | Mean gain at A7, A15 and A22 relative to A0 | `average_advantage` |
| Plasticity ↑ | $P$ | Mean of $\max(0, \Delta)$ | `plasticity` |
| Stability ↑ | $S_{\mathrm{stab}}$ | Mean of $\min(0, \Delta)$ | `stability` |

$\Delta$ is the score change between consecutive checkpoints. We compute these changes per scene for Dynamic IoU and GeoPhys DINOv3, and across the full test set for FVD utility. A stability score of zero indicates no regression.

### Additional Analysis

| Analysis | Metric | Output key | Required input |
| --- | --- | --- | --- |
| Training progress (Fig. 2) | Mean Dynamic IoU Advantage ↑ | `mean_dynamic_iou_advantage` | An independent native Astra run on the 22 training scenes (`dataset.native_control_run`) |
| Adaptation by scene group (Fig. 5) | Mean PSNR (dB) ↑ | `mean_psnr_db` | Four fixed groups of ten test scenes each (`dataset.paper_psnr_groups`) |

Figure 5 averages the per-scene `psnr_rgb_db_mean` values within each group. The repository does not include the group assignments.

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
