"""Shared CLI for the submission's training, testing, and evaluation scripts."""
import argparse
import json
from pathlib import Path

from src.config import load as load_config
from src.evaluation.benchmark import runner
from src.evaluation.rsi import report
from src.io import write_json


def main(action):
    parser = argparse.ArgumentParser(description=f"Omni4D {action}")
    parser.add_argument("--config", nargs=3, metavar=("MODEL", "DATASET", "BASELINE"),
                        help="Profile names or TOML paths, in model/dataset/baseline order")
    parser.add_argument("--run", type=Path, required=True, help="Experiment directory; outputs stay outside source")
    parser.add_argument("--dry-run", action="store_true", help="Prepare or inspect the protocol without model calls")
    args = parser.parse_args()
    run = args.run.resolve()
    if action == "evaluate":
        if not (run / "protocol.json").is_file():
            parser.error("Evaluation requires an existing prepared experiment")
        if args.config and load_config(args.config) != runner.load(run)["config"]:
            parser.error("Evaluation configuration differs from the frozen experiment")
        if args.dry_run:
            protocol = runner.load(run)
            print(json.dumps({"action": "evaluate", "test_versions": protocol["test_versions"],
                              "fvd": "16 uniform frames; I3D-400; full test cohort", "model_calls": 0}, indent=2))
            return
        from src.evaluation.fvd import evaluate as evaluate_fvd
        with runner.lock(run):
            evaluate_fvd(run)
            print(json.dumps(report(run), indent=2))
        return
    if not run.exists():
        if action != "train" or not args.config:
            parser.error("Create an experiment with train.py --config MODEL DATASET BASELINE --run PATH")
        protocol = runner.prepare(run, load_config(args.config))
    else:
        protocol = runner.load(run)
        if args.config and load_config(args.config) != protocol["config"]:
            parser.error("Resume configuration differs from the frozen experiment")
    if args.dry_run:
        print(json.dumps({"run": str(run), "action": action, "tasks": len(protocol["tasks"]),
                          "train_videos": sum(task["split"] == "train" for task in protocol["tasks"]),
                          "test_videos": sum(task["split"] == "test" for task in protocol["tasks"]),
                          "train_order": protocol.get("training_video_ids", protocol["training_order"]),
                          "test_versions": protocol["test_versions"],
                          "model_calls": 0}, indent=2))
        return
    try:
        getattr(runner, action)(run)
    except Exception as error:
        write_json(run / "failure.json", {"stage": action, "type": type(error).__name__, "message": str(error)})
        raise
    if action == "test":
        from src.evaluation.fvd import evaluate as evaluate_fvd
        with runner.lock(run):
            evaluate_fvd(run)
            print(json.dumps(report(run), indent=2))
    else:
        print(json.dumps(report(run), indent=2))
