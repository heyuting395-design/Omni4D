# Experiment guide

Run all commands from the Omni4D repository root.

## Security

Reconstruction and learning request the Codex workspace-write sandbox.
Use an isolated worker for generated code, especially with the local backend.
The agent sandbox does not cover every external rendering or scoring process.
Keep credentials in a secret manager and inject only the required variables
for live runs. Use trusted provider endpoints. Keep session files, logs and
run directories private. Live runs can send task content to providers and incur costs.

## Installation

Run from the repository root with Python 3.12 and Git.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
python thirdparty/install.py
```

`requirements.txt` installs the Python packages. Local scoring also requires
FFmpeg/ffprobe, a C++17 compiler, CUDA 13 development tools, OpenVDB 13, and TBB
installed in the system. These native tools are supplied by the scorer Docker
image when using the container backend.

The installer retrieves pinned upstream sources into `thirdparty/`. For offline
installation from local Git repositories, see [thirdparty](../thirdparty/README.md).

The default model profile uses Docker with the NVIDIA Container Toolkit. Build
the upstream simulation environment, agent, and scorer:

```bash
docker build -f thirdparty/4dcodebench/harness/base/Dockerfile \
  -t 4dcb/sim-base:dev thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/agent/Dockerfile \
  -t omni4d/agent:4dcodebench thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/scorer/Dockerfile \
  -t omni4d/scorer:4dcodebench thirdparty/4dcodebench
```

The scorer image installs its PyTorch, CUDA extensions, and OpenVDB helper. It is
separate from the rendering image, which provides Blender and simulation tools.
Store the image digests and the installed Codex CLI version with reported results;
the upstream agent Dockerfile installs its CLI from npm during the image build.

For an existing local installation, use a copy of
`configs/model/local.example.toml` and set its Python and Blender executables.
After installing `requirements.txt`, install the scorer's native extensions and
compile its OpenVDB helper:

```bash
FORCE_CUDA=1 python -m pip install --no-build-isolation \
  -r thirdparty/4dcodebench/harness/scorer/requirements-cuda.txt
python -m pip install --no-deps \
  -r thirdparty/4dcodebench/harness/scorer/requirements-nodeps.txt
c++ -O2 -std=c++17 thirdparty/4dcodebench/scorer/vdb.cpp \
  -lopenvdb -ltbb -o "$VIRTUAL_ENV/bin/scorer-vdb"
```

Local rendering additionally needs the Blender executable, the Codex CLI, and any
simulation libraries used by generated solutions. The upstream base Dockerfile
specifies Blender 5.2, Taichi, and Warp. The host orchestrator needs Python 3.12+
and Codex for Dream-RSI policy proposals and history summaries, including when
reconstruction itself runs in Docker. Model API credentials are environment
variables.

## Dataset

Place the extracted `omni4d_dataset/` directory beside `Omni4D/`.
The default dataset profile resolves this location relative to the code
repository. Set `OMNI4D_DATA_ROOT` only if the dataset is elsewhere.

The fixed paper protocol contains 62 scenes: 22 ordered online-evolution scenes
and 40 held-out test scenes. `manifests/split.json` records these assignments;
`manifests/catalog.json` records the A1-through-A22 evolution order. No validation
split is used. The four challenging analysis groups in the paper are a separate
grouping whose final membership is not yet included in this release.

The selected 62 scenes contain 415 QA records, including 299 valid Yes/No
questions (106 train, 193 test). The release omits reviewer identifiers and timestamps.

| Category | Evolution training | Held-out test | Total |
| --- | ---: | ---: | ---: |
| Motion | 7 | 21 | 28 |
| Spatial | 8 | 14 | 22 |
| Perceptual | 7 | 5 | 12 |

Within each category, training scenes come first (1/1–1/7, 2/1–2/8, 3/1–3/7).
See `manifests/catalog.json` for the exact IDs and video/QA/mask hashes. The data
layout is:

```text
omni4d_dataset/
  manifests/catalog.json
  manifests/split.json
  1/8.mp4
  1/annotations/8/dynamic_mask.npz
  1/annotations/8/qa.json
  2/...
  3/...
```

Each mask contains `mask` with shape `(frames, height, width)`. Each QA export
contains `questions` and reference frame times `pts`. Video data and model
weights remain external to this repository.

`manifests/split.json` is ready to use. Its first 22 records are the evolution
scenes in the specified order, followed by the 40 test scenes. The loader checks
the complete scene set, split assignments, and evolution order. A test record
has this schema:

```json
{"video_id": "1/8", "split": "test"}
```

The catalog supplies source groups from original-video provenance where available.
For videos where only a delivery-source clip identity is recorded, review their
original source relationships and provide `source_group` overrides when several
clips share an original recording. Source groups and identical video bytes may
not cross splits. This is a reproducibility check, not a certification of hidden
test isolation.

Configure the data and checkpoint locations:

```bash
# Optional: export OMNI4D_DATA_ROOT=/path/to/omni4d_dataset
export OMNI4D_CHECKPOINTS=/path/to/checkpoints
bash thirdparty/4dcodebench/scripts/download_checkpoints.sh "$OMNI4D_CHECKPOINTS"
mkdir -p "$OMNI4D_CHECKPOINTS/i3d"
curl -L --fail 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1' \
  -o "$OMNI4D_CHECKPOINTS/i3d/i3d_torchscript.pt"
```

The checkpoint downloader requires its upstream dependencies and access to any
gated model weights. Existing reference estimates can be supplied through a task's
`reference_data` directory; otherwise the scorer computes them in each run's
evaluation directory. Shared input data are never modified.

## Training and testing

All entry points use `--config MODEL DATASET BASELINE`, in that order. Each value
can be a profile name under `configs/` or an explicit TOML path. Configuration
profiles contain only their own `[model]`, `[dataset]`, or `[baseline]` section.

The `codex` profile uses the paper's GPT-6 Astra backbone. If your provider
uses a different ID, copy `configs/model/codex.toml` to
`configs/model/codex.local.toml`, edit it and pass `codex.local` in place of
`codex`. Prepare the experiment without model calls:

```bash
python scripts/train.py --config codex omni4d dreamrsi \
  --run /path/to/outputs/dreamrsi --dry-run
```

For live Codex runs, supply `OPENAI_BASE_URL` and `OPENAI_API_KEY` through your environment.
For local DeepSeek runs, put Blender, FFmpeg, ffprobe and the Codex CLI on
`PATH`, activate the scorer environment, and set `DEEPSEEK_API_KEY` through
your shell's secret manager. The `deepseek` profile uses `deepseek-flash`.

```bash
export DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
python scripts/train.py --config deepseek omni4d 4dcodebench --run /path/to/outputs/deepseek
python scripts/test.py --run /path/to/outputs/deepseek
```

For the Dream-RSI run prepared above, train, test and aggregate with:

```bash
python scripts/train.py --run /path/to/outputs/dreamrsi
python scripts/test.py --run /path/to/outputs/dreamrsi
python scripts/evaluate.py --run /path/to/outputs/dreamrsi
```

To run the fixed baseline on the same split:

```bash
python scripts/train.py --config codex omni4d 4dcodebench \
  --run /path/to/outputs/4dcodebench
python scripts/test.py --run /path/to/outputs/4dcodebench
```

For 4DCodeBench, `train.py` freezes A0 and records that the method has no learning
stage. Dream-RSI instead explores one training video with Ak, adds its trace to
the cumulative replay pool, runs the official history summarizer and policy
learner, and freezes A(k+1). Replay-qualified incumbents may remain unchanged;
the code does not force a policy update.

Dream-RSI evaluates A0, A7, A15, and A22 on the same 40 test videos, matching the
paper's checkpoint schedule. Each training video is reconstructed with its
preceding policy and then produces the next checkpoint; for example, `3/1`
produces A16 and `3/7` produces A22. The fixed 4DCodeBench control evaluates A0.
Testing starts only after training finishes and verifies every requested frozen
checkpoint before reconstruction. Test tasks never enter the replay pool.

Both baselines allow three complete world deliveries and six hours per candidate.
Dream-RSI additionally allows three candidates per video; the fixed baseline
allows one. This difference is reported and must be accounted for when comparing
methods. The completion monitor counts structurally valid video/world deliveries,
including failed-build recovery, and stops the agent at its declared limit. It
is a cooperative-agent polling budget, not an adversarial enforcement guarantee.

Each task gets a fresh provider configuration and session. Same-video refinements
inherit parent code; cross-video assets are limited to the frozen policy and
history. Reconstruction agents do not receive numeric evaluator feedback.
The Docker backend mounts the current video, task, public checker, and workspace;
the evaluator runs separately. The local backend is intended for development and
does not provide OS access isolation. The benchmark does not claim formal hidden
test certification for either backend.

Completed task records can be reused on resume. Interrupted task directories are
retained and reported explicitly rather than overwritten. Configuration, input,
and source hashes must agree with the prepared protocol. Use a new run directory
after editing source or changing experiment settings.

## Evaluation

`src/evaluation/native_worker.py` invokes the pinned upstream scorer without
changing its formulas. All native reward fields and their unavailable/error
states remain in the candidate's `evaluation/native/results/reward.json`.

| Metric group | Readings |
| --- | --- |
| Appearance and semantics | DINOv3, TIPS, RGB PSNR, RGB SSIM |
| Video distribution | I3D-400 FVD over the complete test cohort; bounded utility |
| Video dynamics | GeoPhys, flow distribution, 2D trajectory DTW |
| Dynamic regions | Native dynamic IoU and Recall using the same native masks and ignored boundary band |
| Geometry | Depth error, Uni3D, scene 3D, mesh validity, interpenetration |
| Synthetic dynamics | 3D trajectory DTW, step-motion EMD, occupancy DTW |
| QA and calibration | Independent video QA, optional context-only Agent QA, self-evaluation correlations |
| RSI | Paper terminal advantage, average advantage, plasticity, stability; parent gains, candidate AULC, checkpoint curves, category/domain transfer |
| Cost | Every reconstruction candidate, policy learning, history summarization, and optional Agent QA |

Video similarity uses frame-aligned planar RGB with no resizing or temporal
warping. PSNR is reported as both the mean of per-frame dB values and the dB of
global mean MSE; exact matches are capped at 100 dB. SSIM uses the installed
FFmpeg implementation. Record its version when reporting these readings.

FVD uses 16 rounded, uniformly spaced RGB frame indices per video, including the
first and last frames. The original Kinetics-400 I3D TorchScript detector applies
its own resizing and rescaling and returns 400 pre-softmax features, following
the [StyleGAN-V detector interface](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py).
Population covariances are used. FVD is computed across all 40 reference videos
and all 40 selected reconstructions at each checkpoint, never averaged per video.
The detector hash, implementation hash, frame indices, and feature vectors are
recorded. Set `baseline.fvd.sha256` to pin a previously verified detector hash.
This explicit implementation convention still requires comparison against the
original experiment's detector and preprocessing before claiming exact numerical
reproduction; the supplied PDF does not specify those artifacts.

`test.py` computes cohort FVD after completing all requested checkpoints.
`evaluate.py --run RUN` recomputes reports and FVD with cached features in the
configured scorer environment; no coding-agent or QA API calls are made.
Missing weights, incomplete cohorts, and invalid videos raise errors rather
than silently dropping scenes. For a CPU scorer set `baseline.fvd.device = "cpu"`.

`paper_rsi.csv` reports the 12 entries in Tables 2/3: four evolution statistics
for FVD utility, Dynamic IoU, and GeoPhys DINOv3. FVD utility is
`q = 2155.4597 / (2155.4597 + FVD)`. Terminal advantage is `mean(A22 - A0)`;
average advantage averages gains over A7/A15/A22 relative to A0. Plasticity
averages positive adjacent-checkpoint changes; stability is the negative mean
regression, so zero is best. IoU and GeoPhys use scene-wise changes; FVD uses
cohort utility changes. All require the complete fixed 40-scene, four-checkpoint
set. A fixed A0 baseline has raw scores but no measured evolution statistics.

For Figure 5, supply `dataset.paper_psnr_groups` as the path to a JSON object
whose keys are `physical_changes`, `multiple_objects`, `temporal_detail`, and
`spatial_detail`, each containing the paper's ten held-out video IDs (for example,
`"1/8"`). Group membership is frozen into the experiment protocol. The report
does not substitute Motion/Spatial/Perceptual or invent missing memberships.
For Figure 2, first collect independent native reconstructions of all 22 evolution
videos with `baseline.training_control = true` in a 4dcodebench profile. This
reconstructs training videos at A0 without learning. Set `dataset.native_control_run`
to that completed run when preparing the evolving experiment; control scores and
their row hashes are frozen into its protocol. `paper_training_groups.csv` reports
Dynamic IoU advantages over the control for A1–3, A4–7, A8–10, A11–15, A16–18,
and A19–22. The backbone must match between runs; use the paper's Astra backbone
for its native-Astra comparison. The internal evaluator's paper-specific
prediction mapping is unavailable. The calibration report instead pairs
each candidate's self-assessment with its measured metrics in
`scores/self_evaluation_pairs.csv` and reports correlations by split and checkpoint.

To enable video QA, configure `[model.judge]`, set its API environment variables,
and set `enabled = true`. Requests contain questions and frames from frozen
reference windows in the candidate video; reference answers are never sent.
Unknown answers are reported with lower/upper accuracy bounds, and balanced
accuracy is reported separately. Judge responses retain token usage.
Deleted questions, null reference answers, and `Unobservable` reference labels
are excluded with explicit counts before making judge requests.

`baseline.visual_self_evaluation` requests video-linked judgments from the
reconstruction agent. Missing, stale, or malformed judgments remain explicit.
`baseline.agent_qa` is enabled by default for both baselines, matching the original
experiment protocol. It resumes an isolated copy of the reconstruction
session without tools or new images, to measure retained reference-video
understanding. Its score is separate from generated-video QA. Tool use invalidates
the context-only follow-up.

The outer benchmark reports raw metrics separately, with lower depth error
treated as improvement. No average across incompatible metric units is called
an official total. Missing values remain missing. Paired confidence intervals
resample original source groups. Learning curves use the same available test
videos at each reported checkpoint, and exclude training-video scores.
Candidate AULC is a left-continuous best-score curve over the fixed candidate
budget; checkpoint AUC is separately named and uses trapezoidal integration
over training-video indices. Self-evaluation correlations are descriptive
candidate-level statistics, not independent-video significance tests.

Optional `memory_labels.json` in the run directory supplies independently reviewed
write/recall/update/transfer labels for `src/evaluation/reuse.py`. Without those
labels, memory-mechanism readings stay unknown. ON/OFF causal effects are not
inferred from an A0-versus-Ak score difference.

## Outputs

```text
RUN/
  protocol.json                 Frozen configuration, ordered tasks, source hashes
  inputs/                       Frozen QA and masks; videos referenced by hash
  checkpoints/A0, A1, .../       Immutable policies and training history
  train/, validation/, test/    Task workspaces and all candidate reconstructions
  replay/, learning/, summaries/
  selection.json                Validation selection or fixed-checkpoint declaration
  scores/
    reconstruction.csv          Per-task native and supplemental metrics
    category_summary.csv        Motion / Spatial / Perceptual results and coverage
    paired_gains.csv            Per-video Ak minus A0, plus direction-aware improvement
    transfer_summary.csv        Category/domain paired gains and source-group intervals
    learning_curves.csv         Fixed matched-test-set curves by checkpoint
    checkpoint_auc.csv          Trapezoidal checkpoint curve areas
    fvd.json, fvd_features/     Cohort FVD, detector identity, cached clip features
    paper_rsi.csv              Four paper statistics for each of three task metrics
    paper_psnr.csv             Four fixed ten-video groups, when supplied
    paper_training_groups.csv Six ordered groups versus independent native control
    paper_status.json          Coverage and missing paper protocol inputs
    refinement.csv              Within-video gain, failure rate, threshold, candidate AULC
    parent_improvements.csv     Same-video child-minus-parent metrics
    costs.csv, cost_summary.csv Stage costs, including all candidates
    self_evaluation_calibration.csv
    memory_metrics.json, summary.json
```

## Third-party attribution

4DCodeBench revision: `6c466be34107d7f388f30f97bf059b68ba1a21b0`.
Dream-RSI revision: `8ec35bd2538220517ce1bfca4282db21b8c518db`.
See `thirdparty/README.md`, `thirdparty/sources.toml`, upstream license files,
and each dependency's `UPSTREAM.json` for origins and per-file hashes. Cross-video
task scheduling and history transfer are benchmark adapters and should be
described as such when reporting Dream-RSI results.


## Citation and release scope

Please cite *From Glimpses to Worlds: Online Evolving Agentic 4D Visual Intelligence for Complex Object Interaction*
and identify this version as Omni4D-Evolve English QA. The translated prompts
can affect model responses. Report the annotation language and catalog hash
when comparing results. The original answer labels and evidence windows are preserved.

No project-wide license is specified in this snapshot. Third-party code,
weights and source videos have separate terms.
