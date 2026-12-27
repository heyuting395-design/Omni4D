"""Run the pinned scorer and supplemental metrics in the scoring environment."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

from src.io import read_json, write_json


def execute(folder):
    folder = Path(folder).resolve()
    spec = read_json(folder / "evaluation/spec.json")
    evaluation = folder / "evaluation"
    started = time.monotonic()
    case = spec["case"]
    world = folder / "workspace/world"
    video = evaluation / "cases" / case / "reference.mp4"
    data = evaluation / "data"
    manifest = evaluation / "manifest.json"
    write_json(manifest, [{"case": case, "world": "runs/workspace/world", "out": "runs/evaluation/native"}])
    common = ["--manifest", str(manifest), "--cases", str(evaluation / "cases"),
              "--data", str(data), "--checkpoints", spec["checkpoints"]]
    stages = {}
    for stage, arguments in (("prepare", ["-m", "scorer.prepare", *common]),
                              ("score", ["-m", "scorer", *common, "--runs", str(folder)])):
        with (evaluation / (stage + ".log")).open("w") as log:
            result = subprocess.run([sys.executable, *arguments], stdout=log, stderr=subprocess.STDOUT)
        stages[stage] = result.returncode
    reward = evaluation / "native/results/reward.json"
    metrics = read_json(reward) if reward.is_file() else {}
    supplemental = {}
    try:
        from .video import similarity
        metrics.update(similarity(video, world / "render.mp4"))
        supplemental["video_similarity"] = "complete"
    except Exception as error:
        supplemental["video_similarity"] = str(error)
    annotation = data / case / "annotation"
    reference_world = data / case / "world"
    try:
        from .dynamic import evaluate
        # The native geometry/video gates also govern supplemental mask scores.
        from scorer.gate import video_gate, world_gate
        _, gate = video_gate(world / "render.mp4", video)
        if not gate["ok"] or not world_gate(world.parent)["ok"]:
            raise ValueError("Native submission gate rejected the world")
        metrics.update(evaluate(annotation if (annotation / "dynamic_mask.npz").is_file() else None,
                                world, reference_world if reference_world.is_dir() else None))
        supplemental["dynamic_recall"] = "complete"
    except Exception as error:
        supplemental["dynamic_recall"] = str(error)
    write_json(evaluation / "usage.json", {"wall_seconds": time.monotonic()-started,
               "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
               "usage_status": "native_metric_passes; video QA is accounted separately"})
    if (annotation / "qa.json").is_file():
        try:
            from .qa import evaluate
            qa = evaluate(annotation / "qa.json", world / "render.mp4", spec["judge"], evaluation / "qa")
            metrics.update({key: qa.get(key) for key in ("qa_accuracy", "qa_balanced_accuracy")})
            supplemental["qa"] = qa["status"]
        except Exception as error:
            supplemental["qa"] = str(error)
    else:
        supplemental["qa"] = "not_applicable"
    result = {"metrics": metrics, "native_stages": stages, "supplemental_status": supplemental,
              "status": "complete" if not any(stages.values()) and all(
                  value in {"complete", "disabled", "not_applicable"} for value in supplemental.values()) else "incomplete"}
    write_json(evaluation / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    execute(parser.parse_args().candidate)
