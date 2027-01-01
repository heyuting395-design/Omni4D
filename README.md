<p align="center">
  <img src="assets/eager4d.svg" width="464" alt="EAGER4D">
</p>

<h1 align="center">From Glimpses to Worlds:<br>Online Evolving Agentic 4D Visual Intelligence for Complex Object Interaction</h1>

<p align="center">
  <a href="#dataset"><img src="https://img.shields.io/badge/Benchmark-Omni4D--Evolve-2463A6?logo=github&amp;logoColor=white" alt="Benchmark: Omni4D-Evolve"></a>
  <a href="https://github.com/Lijiaxin0111/EAGER4D"><img src="https://img.shields.io/badge/Method-EAGER4D-16846C?logo=github&amp;logoColor=white" alt="Method: EAGER4D"></a>
  <a href="https://huggingface.co/datasets/AlysonIrene/Omni4D-Evolve"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-E8A317?logo=huggingface&amp;logoColor=white" alt="Dataset on Hugging Face"></a>
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv: Coming Soon">
  <a href="https://lijiaxin0111.github.io/Omni4D-ProjectWeb/"><img src="https://img.shields.io/badge/-Project%20Page-64748B?logo=googlechrome&amp;logoColor=white&amp;labelColor=555" alt="Project Page"></a>
</p>

**Omni4D-Evolve** is a benchmark for studying how agents improve at 4D reconstruction as they encounter new scenes. It comprises 62 monocular videos of complex object interactions. From sparse observations, an agent must reconstruct the 3D scene over time, including fast motions and changes in object state that may occur between sampled frames.

To measure how well experience transfers across scenes, we update the agent’s policy over 22 training videos and evaluate it on the same 40 held-out videos before training and after 7, 15, and 22 videos.

This repository contains the **Omni4D-Evolve benchmark** and two baselines. The [EAGER4D implementation](https://github.com/Lijiaxin0111/EAGER4D) is maintained separately.

| Baseline | Online evolution | Test checkpoints |
| --- | --- | --- |
| [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) | Uses the initial harness (A0) for every scene. | A0 |
| [Dream-RSI](https://github.com/google-research/dream-rsi) | Updates the exploration policy by replaying recorded discovery trees. | A0, A7, A15, A22 |

## 🚀 Start here

### Clone the repository

```bash
git clone https://github.com/heyuting395-design/Omni4D.git
cd Omni4D
```

### 🐳 Docker and baseline requirements

- Python 3.12 and Git
- NVIDIA GPU
- Docker with NVIDIA Container Toolkit
- Codex CLI on the host for Dream-RSI

```bash
pip install -r requirements.txt
bash scripts/setup_baselines.sh
```

<a id="dataset"></a>

## 🎬 Dataset

Download [Omni4D-Evolve](https://huggingface.co/datasets/AlysonIrene/Omni4D-Evolve) from the repository root. While the dataset is private, sign in with an authorized account using `hf auth login`.

```bash
hf download AlysonIrene/Omni4D-Evolve --repo-type dataset --local-dir ../omni4d_dataset
```

For a different location, set `OMNI4D_DATA_ROOT` to the dataset directory.

| Split | Scene IDs | Videos | Scored questions |
| --- | --- | ---: | ---: |
| Training | `train/1` – `train/22` | 22 | 106 |
| Test | `test/1` – `test/40` | 40 | 193 |
| **Total** | | **62** | **299** |

```text
omni4d_dataset/
├── manifests/
│   ├── catalog.json
│   └── split.json
├── train/
│   ├── 1.mp4 … 22.mp4
│   └── annotations/1/ … 22/
└── test/
    ├── 1.mp4 … 40.mp4
    └── annotations/1/ … 40/
```

Each video has a matching annotation directory. For example, `test/1.mp4` pairs with `test/annotations/1/dynamic_mask.npz` and `test/annotations/1/qa.json`.

Follow the numeric training order in [split.json](manifests/split.json). Evaluate each frozen checkpoint on the same 40 test videos. The [catalog](manifests/catalog.json) lists scene descriptions and file hashes.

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

<a id="run-the-baselines"></a>

## 🧪 Run the baselines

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

## 🎯 Evaluation

```bash
python scripts/evaluate.py --run "$run"
```

Evaluation results are saved in `$run/scores/`.

<a id="metrics"></a>

## 📊 Metrics

### Task Metrics

We compute FVD over all 40 test videos at each checkpoint using 16 uniformly sampled frames per video. We measure Dynamic IoU and GeoPhys DINOv3 per scene.

| Metric | Evaluation target | Output key |
| --- | --- | --- |
| FVD ↓ | Video-distribution similarity | `fvd` |
| FVD (bounded utility) ↑ | Video-distribution similarity on a normalized scale | `bounded_utility` |
| Dynamic IoU ↑ | Dynamic-region alignment | `dynamic_iou` |
| GeoPhys DINOv3 ↑ | Physical plausibility | `geophys_dinov3` |

### Evolution Metrics

| Metric | Symbol | Definition | Output key |
| --- | --- | --- | --- |
| Terminal Advantage ↑ | $\mathrm{Term.}$ | Gain at A22 relative to A0 | `terminal_advantage` |
| Average Advantage ↑ | $\bar{\Delta}$ | Mean gain at A7, A15 and A22 relative to A0 | `average_advantage` |
| Plasticity ↑ | $P$ | Mean stepwise gain, counting losses as zero | `plasticity` |
| Stability ↑ | $S_{\mathrm{stab}}$ | Mean stepwise change, counting gains as zero | `stability` |

### Additional Analysis

| Analysis | Metric | Output key |
| --- | --- | --- |
| Training progress | Mean Dynamic IoU Advantage over native Astra ↑ | `mean_dynamic_iou_advantage` |
| Adaptation by scene group | Mean PSNR (dB) ↑ | `mean_psnr_db` |

## 📂 Repository layout

```text
configs/              Model, dataset and baseline profiles
manifests/            Scene catalog and ordered split
scripts/              Training, testing and evaluation entry points
src/methods/          Baseline adapters
src/reconstruction/   Agent sessions and reconstruction budgets
src/evaluation/       Scoring, checkpoint comparisons and reports
thirdparty/           Dependency installer and pinned revisions
```

## 📄 License

Original Omni4D-Evolve code and documentation are released under the [MIT License](LICENSE). This license does not cover third-party code, datasets, videos, or model weights.

Dream-RSI uses the [Apache License 2.0](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/LICENSE). The [4DCodeBench revision used here](https://github.com/4DCodeBench/4DCodeBench/tree/6c466be34107d7f388f30f97bf059b68ba1a21b0) has no top-level license file. Check with the authors before redistributing their code. Datasets and model weights may have separate terms.

## 🙏 Acknowledgments

We thank the [Dream-RSI](https://github.com/google-research/dream-rsi) team for the policy search tools and the [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) team for the reconstruction environment and scoring tools.

## 📬 Contact

For questions or bug reports, open a [GitHub issue](https://github.com/heyuting395-design/Omni4D/issues).
