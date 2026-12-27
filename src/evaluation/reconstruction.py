"""Stage reference inputs outside the agent workspace and invoke the scorer."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from src.config import ROOT
from src.io import read_json, write_json
from src.process import run_logged


def evaluate(task, candidate, config):
    candidate = Path(candidate).resolve()
    folder = candidate / "evaluation"
    folder.mkdir(exist_ok=False)
    case = task["kind"] + "/" + task["id"]
    video = folder / "cases" / case / "reference.mp4"
    video.parent.mkdir(parents=True)
    shutil.copyfile(task["video"], video)
    data = folder / "data" / case
    if task.get("reference_data"):
        shutil.copytree(task["reference_data"], data)
    else:
        data.mkdir(parents=True)
    if task.get("annotation"):
        annotation = data / "annotation"
        annotation.mkdir(exist_ok=True)
        for name in ("qa.json", "dynamic_mask.npz"):
            source = Path(task["annotation"]) / name
            if source.is_file():
                shutil.copyfile(source, annotation / name)
    model = config["model"]
    docker = model["backend"] == "docker"
    spec = {"case": case, "checkpoints": "/checkpoints" if docker else config["dataset"]["checkpoints"],
            "judge": model.get("judge", {"enabled": False})}
    write_json(folder / "spec.json", spec)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(model.get("evaluation_gpu", model.get("gpu", "0")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    upstream = ROOT / "thirdparty/4dcodebench"
    env["PYTHONPATH"] = os.pathsep.join((str(upstream), str(ROOT)))
    command = [model.get("scorer_python", sys.executable), "-m", "src.evaluation.native_worker",
               "--candidate", str(candidate)]
    container = "omni4d-score-" + uuid.uuid4().hex[:12]
    if docker:
        judge = spec["judge"]
        api = [item for key in ("api_key_env", "api_base_env") if judge.get("enabled")
               for item in ("-e", judge[key])]
        command = ["docker", "run", "--rm", "--name", container, "--entrypoint", "python",
                   "--gpus", f"device={model.get('evaluation_gpu', model.get('gpu', '0'))}",
                   "--shm-size", "8g", "-e", "PYTHONPATH=/native:/code", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   *api, "-v", f"{candidate}:/run", "-v", f"{candidate / 'workspace'}:/run/workspace:ro",
                   "-v", f"{upstream}:/native:ro", "-v", f"{ROOT / 'src'}:/code/src:ro",
                   "-v", f"{config['dataset']['checkpoints']}:/checkpoints:ro", model["scorer_image"],
                   "-m", "src.evaluation.native_worker", "--candidate", "/run"]
    try:
        returncode = run_logged(command, folder / "worker.log", cwd=ROOT, env=env,
                                timeout=config["baseline"]["score_timeout_sec"])
        if returncode:
            raise RuntimeError(f"Scoring worker exited {returncode}; inspect {folder / 'worker.log'}")
    finally:
        if docker:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    return read_json(folder / "result.json")
