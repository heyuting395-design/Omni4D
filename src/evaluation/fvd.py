"""Cohort FVD using 16 uniform frames and Kinetics-400 I3D logits.

Run through scripts/evaluate.py; the worker uses the configured scorer environment.
The detector owns spatial resizing and RGB rescaling, as in StyleGAN-V's FVD.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

from src.config import ROOT
from src.io import file_hash, read_json, write_json
from src.process import run_logged

F0 = 2155.4597
DETECTOR_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"
PROTOCOL = "i3d400-uniform16-rgb-round-linspace-population-covariance-v1"


def distance(reference, prediction):
    """Compute Gaussian Frechet distance stably even with fewer clips than features."""
    import numpy as np
    x, y = np.asarray(reference, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or min(len(x), len(y)) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("FVD requires two finite feature matrices with at least two videos")
    delta = x.mean(0) - y.mean(0)
    x, y = x - x.mean(0), y - y.mean(0)
    # The nonzero singular values equal those of the covariance square-root product.
    cross = np.linalg.svd(x @ y.T / math.sqrt(len(x) * len(y)), compute_uv=False).sum()
    variance = (x * x).sum() / len(x) + (y * y).sum() / len(y)
    value = float(delta @ delta + variance - 2 * cross)
    if value < -1e-7 * max(1.0, float(variance)):
        raise ArithmeticError("Negative FVD beyond numerical tolerance")
    return max(0.0, value)


def frames(video):
    """Decode RGB at rounded, uniformly spaced frame indices, including both ends."""
    import cv2
    import numpy as np
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or count < 16:
            raise ValueError(f"FVD needs at least 16 readable frames: {video}")
        indices = np.rint(np.linspace(0, count - 1, 16)).astype(int).tolist()
        selected = []
        for index in range(count):
            ok = capture.grab()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}: {video}")
            if index in indices:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {index}: {video}")
                selected.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(selected), indices
    finally:
        capture.release()


def worker(specification):
    import cv2
    import numpy as np
    import torch
    spec = read_json(specification)
    checkpoint = Path(spec["checkpoint"])
    digest = file_hash(checkpoint)
    if spec.get("expected_sha256") and digest != spec["expected_sha256"]:
        raise ValueError("I3D checkpoint does not match its configured SHA-256")
    device = spec.get("device", "cuda")
    detector = torch.jit.load(str(checkpoint), map_location=device).eval()
    output = Path(spec["output"])
    cache = output.parent / "fvd_features"
    cache.mkdir(parents=True, exist_ok=True)
    algorithm = file_hash(Path(__file__))

    def features(video):
        video_digest = file_hash(video)
        path = cache / f"{video_digest}-{digest}-{algorithm}.json"
        if path.is_file():
            record = read_json(path)
        else:
            rgb, indices = frames(video)
            tensor = torch.from_numpy(rgb).permute(3, 0, 1, 2).contiguous().unsqueeze(0).to(device, torch.float32)
            with torch.inference_mode():
                value = detector(tensor, rescale=True, resize=True, return_features=True)
            feature = value.detach().cpu().numpy().reshape(-1)
            if feature.shape != (400,) or not np.isfinite(feature).all():
                raise ValueError("Expected 400 finite pre-softmax I3D features")
            record = {"video_sha256": video_digest, "detector_sha256": digest,
                      "implementation_sha256": algorithm, "protocol": PROTOCOL,
                      "frame_indices": indices, "features": feature.tolist()}
            write_json(path, record)
        value = np.asarray(record["features"], dtype=np.float64)
        if value.shape != (400,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid cached features: {path}")
        return value

    reference = np.stack([features(item["reference"]) for item in spec["tasks"]])
    results, prediction_hashes = [], {}
    for version in spec["versions"]:
        prediction = np.stack([features(item["predictions"][version]) for item in spec["tasks"]])
        value = distance(reference, prediction)
        results.append({"version": version, "n_videos": len(reference), "fvd": value,
                        "bounded_utility": F0 / (F0 + value)})
        prediction_hashes[version] = {item["task_id"]: file_hash(item["predictions"][version])
                                      for item in spec["tasks"]}
    write_json(output, {"status": "complete", "protocol": PROTOCOL, "F0": F0,
                        "detector_sha256": digest, "implementation_sha256": algorithm,
                        "torch_version": torch.__version__, "numpy_version": np.__version__,
                        "opencv_version": cv2.__version__,
                        "reference_sha256": {item["task_id"]: file_hash(item["reference"]) for item in spec["tasks"]},
                        "prediction_sha256": prediction_hashes,
                        "task_ids": [item["task_id"] for item in spec["tasks"]], "results": results})


def evaluate(run):
    """Evaluate selected final renders, requiring every frozen test task at every version."""
    run = Path(run).resolve()
    from .benchmark.runner import load
    protocol = load(run)
    config = protocol["config"]
    options = config["baseline"].get("fvd", {})
    if not options.get("enabled", True):
        write_json(run / "scores/fvd.json", {"status": "disabled", "results": []})
        return
    model = config["model"]
    docker = model["backend"] == "docker"
    tasks = [item for item in protocol["tasks"] if item["split"] == "test"]
    if len(tasks) < 2:
        raise ValueError("Cohort FVD requires at least two test videos")
    versions = protocol["test_versions"]
    items, mounts = [], []
    for task in tasks:
        reference = Path(task["video"]).resolve()
        mounted = f"/references/{task['id']}.mp4"
        mounts.extend(["-v", f"{reference}:{mounted}:ro"])
        predictions = {}
        for version in versions:
            folder = run / "test" / version / task["id"]
            if not (folder / "row.json").is_file():
                raise ValueError(f"Incomplete test cohort: {version}/{task['id']}")
            selected = read_json(folder / "selected.json")["candidate"]
            candidate = (folder / selected).resolve()
            if not candidate.is_relative_to(folder.resolve()):
                raise ValueError("Selected candidate escapes its task directory")
            if config["baseline"]["name"] == "dreamrsi":
                candidate = candidate / "reconstruction"
            video = (candidate / "workspace/world/render.mp4").resolve()
            if not video.is_relative_to(run) or not video.is_file():
                raise ValueError(f"Missing selected video: {video}")
            predictions[version] = str(Path("/run") / video.relative_to(run)) if docker else str(video)
        items.append({"task_id": task["id"], "reference": mounted if docker else str(reference),
                      "predictions": predictions})
    checkpoint_name = options.get("checkpoint", "i3d/i3d_torchscript.pt")
    checkpoint = (Path(config["dataset"]["checkpoints"]) / checkpoint_name).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Install the I3D-400 TorchScript detector at {checkpoint}; source: {DETECTOR_URL}")
    scores = run / "scores"
    scores.mkdir(exist_ok=True)
    spec = {"tasks": items, "versions": versions, "device": options.get("device", "cuda"),
            "checkpoint": f"/checkpoints/{checkpoint_name}" if docker else str(checkpoint),
            "expected_sha256": options.get("sha256"),
            "output": "/run/scores/fvd.json" if docker else str(scores / "fvd.json")}
    write_json(scores / "fvd_spec.json", spec)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES=str(model.get("evaluation_gpu", model.get("gpu", "0"))))
    command = [model.get("scorer_python", sys.executable), "-m", "src.evaluation.fvd",
               "--spec", str(scores / "fvd_spec.json")]
    container = "omni4d-fvd-" + uuid.uuid4().hex[:12]
    if docker:
        gpu = (["--gpus", f"device={model.get('evaluation_gpu', model.get('gpu', '0'))}"]
               if spec["device"] == "cuda" else [])
        command = ["docker", "run", "--rm", "--name", container, "--entrypoint", "python",
                   *gpu,
                   "-e", "PYTHONPATH=/code", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   "-v", f"{run}:/run", "-v", f"{ROOT / 'src'}:/code/src:ro",
                   "-v", f"{config['dataset']['checkpoints']}:/checkpoints:ro", *mounts,
                   model["scorer_image"], "-m", "src.evaluation.fvd", "--spec", "/run/scores/fvd_spec.json"]
    try:
        status = run_logged(command, scores / "fvd_worker.log", cwd=ROOT, env=env,
                            timeout=config["baseline"]["score_timeout_sec"])
        if status:
            raise RuntimeError(f"FVD worker exited {status}; inspect {scores / 'fvd_worker.log'}")
    finally:
        if docker:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    worker(parser.parse_args().spec)
