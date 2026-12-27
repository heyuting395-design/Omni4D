"""Resolve model/dataset/baseline profiles without machine-specific defaults."""
from __future__ import annotations

import os
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def profile(group, value):
    path = Path(value)
    if not path.is_file():
        path = ROOT / "configs" / group / (value + ".toml")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {group} profile: {value}")
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(document) != {group}:
        raise ValueError(f"{path} must contain only [{group}] and its subtables")
    return document[group]


def path_value(value):
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"Set the environment variable in path: {value}")
    path = Path(expanded)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load(selection):
    if len(selection) != 3:
        raise ValueError("--config requires MODEL DATASET BASELINE, in that order")
    config = {name: profile(name, value) for name, value in
              zip(("model", "dataset", "baseline"), selection, strict=True)}
    model, dataset, baseline = (config[key] for key in ("model", "dataset", "baseline"))
    if baseline["name"] not in {"4dcodebench", "dreamrsi"}:
        raise ValueError("baseline.name must be 4dcodebench or dreamrsi")
    if not model.get("name"):
        raise ValueError("model.name must be an explicit provider model ID")
    for key in ("python", "scorer_python", "blender"):
        if model.get(key) and ("/" in model[key] or "$" in model[key]):
            model[key] = str(path_value(model[key]))
    root_env = dataset.pop("root_env", None)
    if root_env and os.environ.get(root_env):
        dataset["root"] = os.environ[root_env]
    for key in ("root", "manifest", "checkpoints"):
        dataset[key] = str(path_value(dataset[key]))
    if dataset.get("catalog"):
        dataset["catalog"] = str(path_value(dataset["catalog"]))
    for key in ("paper_psnr_groups", "native_control_run"):
        if dataset.get(key):
            dataset[key] = str(path_value(dataset[key]))
    for key in ("candidate_budget", "width", "learning_rounds", "max_completed_reconstructions", "timeout_sec", "score_timeout_sec"):
        if type(baseline.get(key)) is not int or baseline[key] < 1:
            raise ValueError(f"baseline.{key} must be a positive integer")
    if type(baseline.get("refine")) is not int or baseline["refine"] < 0:
        raise ValueError("baseline.refine must be a nonnegative integer")
    if baseline["candidate_budget"] > baseline["width"] * (baseline["refine"] + 1):
        raise ValueError("Candidate budget exceeds the exploration grid")
    if model.get("backend") not in {"docker", "local"}:
        raise ValueError("model.backend must be docker or local")
    if baseline.get("feedback_metric") not in {"semantic_dinov3", "semantic_tips", "ssim_rgb_mean"}:
        raise ValueError("Internal feedback must be an annotation-free similarity metric")
    if not 0 <= baseline.get("success_threshold", 0.8) <= 1:
        raise ValueError("baseline.success_threshold must be in [0,1]")
    fvd = baseline.get("fvd", {})
    checkpoint = Path(fvd.get("checkpoint", "i3d/i3d_torchscript.pt"))
    if checkpoint.is_absolute() or ".." in checkpoint.parts:
        raise ValueError("baseline.fvd.checkpoint must be relative to dataset.checkpoints")
    if fvd.get("device", "cuda") not in {"cuda", "cpu"}:
        raise ValueError("baseline.fvd.device must be cuda or cpu")
    if fvd.get("sha256"):
        import re
        if not re.fullmatch(r"[0-9a-f]{64}", fvd["sha256"]):
            raise ValueError("baseline.fvd.sha256 must be a lowercase SHA-256 digest")
    return config
