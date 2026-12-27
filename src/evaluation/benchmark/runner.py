"""Ordered training, immutable checkpoint selection, and frozen held-out testing."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil

from src.config import ROOT
from src.io import file_hash, finite, read_json, tree_hashes, write_json
from .checkpoint import freeze, verify
from .dataset import load_tasks, verify_videos


def source_hashes():
    result = {"src/" + name: value for name, value in tree_hashes(ROOT / "src").items()}
    for dependency in ("4dcodebench", "dreamrsi"):
        directory = ROOT / "thirdparty" / dependency
        result.update({"thirdparty/" + dependency + "/" + name: value
                       for name, value in tree_hashes(directory).items()})
    return result


def prepare(run, config):
    run = Path(run).resolve()
    if run.exists():
        raise FileExistsError(f"Run already exists: {run}")
    tasks = load_tasks(config["dataset"])
    if config["baseline"]["name"] == "dreamrsi" and not any(t["split"] == "train" for t in tasks):
        raise ValueError("Dream-RSI requires ordered training videos")
    for dependency in ("4dcodebench", "dreamrsi"):
        if not (ROOT / "thirdparty" / dependency / "UPSTREAM.json").is_file():
            raise FileNotFoundError("Run python thirdparty/install.py first")
    train_count = sum(task["split"] == "train" for task in tasks)
    requested = config["baseline"].get("checkpoints", [])
    versions = sorted(set(requested or [0, train_count])) if config["baseline"]["name"] == "dreamrsi" else [0]
    if any(type(index) is not int or index < 0 or index > train_count for index in versions):
        raise ValueError("Requested checkpoint is outside the training sequence")
    versions = sorted(set([0, *versions]))
    run.mkdir(parents=True)
    for task in tasks:
        if task.get("annotation"):
            source = Path(task["annotation"])
            frozen = run / "inputs" / task["id"] / "annotation"
            frozen.mkdir(parents=True)
            for name in ("qa.json", "dynamic_mask.npz"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, frozen / name)
            task["annotation"] = str(frozen)
            task["annotation_hashes"] = tree_hashes(frozen)
        if task.get("reference_data"):
            task["reference_hashes"] = tree_hashes(task["reference_data"])
    protocol = {"schema_version": 1, "name": "omni4d-cross-video-v1", "config": config,
                "tasks": tasks, "source_hashes": source_hashes(), "test_versions": [f"A{k}" for k in versions],
                "training_order": [task["id"] for task in tasks if task["split"] == "train"],
                "training_video_ids": [task.get("video_id", task["id"]) for task in tasks if task["split"] == "train"],
                "selection": "maximum annotation-free internal feedback per video",
                "cross_video_updates": "train_only", "validation_selects": "AK only; never updates policy",
                "formal_hidden_test": False}
    if config["dataset"].get("paper_psnr_groups"):
        protocol["paper_psnr_groups"] = read_json(config["dataset"]["paper_psnr_groups"])
    if config["dataset"].get("native_control_run"):
        control = Path(config["dataset"]["native_control_run"])
        control_protocol = read_json(control / "protocol.json")
        if (control_protocol["config"]["baseline"]["name"] != "4dcodebench"
                or control_protocol["config"]["model"]["name"] != config["model"]["name"]):
            raise ValueError("Native training control must use 4dcodebench and the same backbone model")
        readings = {}
        for task in [item for item in tasks if item["split"] == "train"]:
            path = control / "train/A0" / task["id"] / "row.json"
            row = read_json(path)
            control_task = next((item for item in control_protocol["tasks"] if item["id"] == task["id"]), {})
            value = row["metrics"].get("dynamic_iou")
            if (not finite(value) or control_task.get("video_sha256") != task.get("video_sha256")
                    or control_task.get("annotation_hashes") != task.get("annotation_hashes")
                    or row["version"] != "A0" or row["task_id"] != task["id"]):
                raise ValueError(f"Missing, mismatched, or nonfinite native training control: {task['id']}")
            readings[task["id"]] = {"dynamic_iou": value, "row_sha256": file_hash(path)}
        protocol["native_training_control"] = {"model": config["model"]["name"], "readings": readings,
                                                "protocol_sha256": file_hash(control / "protocol.json")}
    write_json(run / "protocol.json", protocol)
    (run / "protocol.sha256").write_text(file_hash(run / "protocol.json") + "\n")
    initial = run / "inputs/initial_policy.py"
    initial.parent.mkdir(exist_ok=True)
    initial.write_text("from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\n")
    freeze(run, "A0", initial)
    write_json(run / "state.json", {"status": "prepared", "trained_videos": 0})
    return protocol


def load(run):
    run = Path(run).resolve()
    if file_hash(run / "protocol.json") != (run / "protocol.sha256").read_text().strip():
        raise ValueError("Experiment protocol changed after preparation")
    protocol = read_json(run / "protocol.json")
    if protocol.get("name") != "omni4d-cross-video-v1":
        raise ValueError("Unrecognized experiment protocol")
    if protocol["source_hashes"] != source_hashes():
        raise ValueError("Source changed after preparation; restore its recorded version or start a new run")
    verify_videos(protocol["tasks"])
    for task in protocol["tasks"]:
        if task.get("annotation_hashes") is not None and tree_hashes(task["annotation"]) != task["annotation_hashes"]:
            raise ValueError(f"Frozen annotation changed: {task['id']}")
        if task.get("reference_hashes") is not None and tree_hashes(task["reference_data"]) != task["reference_hashes"]:
            raise ValueError(f"Reference data changed: {task['id']}")
    return protocol


@contextmanager
def lock(run):
    with (Path(run) / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute_task(run, protocol, task, version, stage):
    from src.methods import dreamrsi, four_d_codebench
    run = Path(run)
    folder = run / stage / version / task["id"]
    if (folder / "row.json").is_file():
        return read_json(folder / "row.json")
    if folder.exists():
        raise RuntimeError(f"Incomplete task retained at {folder}; inspect it before retrying in a new run")
    checkpoint = run / "checkpoints" / version
    verify(checkpoint)
    adapter = dreamrsi if protocol["config"]["baseline"]["name"] == "dreamrsi" else four_d_codebench
    result = adapter.run(task, folder, checkpoint, protocol["config"])
    row = {"task_id": task["id"], "source_group": task["source_group"], "kind": task["kind"],
           "video_id": task.get("video_id", task["id"]), "category": task.get("category", "unspecified"),
           "evaluation_group": task["evaluation_group"], "split": task["split"], "version": version,
           "method": protocol["config"]["baseline"]["name"], "model": protocol["config"]["model"]["name"],
           "checkpoint_sha256": file_hash(checkpoint / "checkpoint.json"), **result}
    write_json(folder / "row.json", row)
    verify(checkpoint)
    return row


def train(run):
    from src.methods.dreamrsi import learn
    run = Path(run)
    with lock(run):
        protocol = load(run)
        config = protocol["config"]
        tasks = [task for task in protocol["tasks"] if task["split"] == "train"]
        if config["baseline"]["name"] == "4dcodebench":
            if config["baseline"].get("training_control", False):
                for task in tasks:
                    execute_task(run, protocol, task, "A0", "train")
            write_json(run / "state.json", {"status": "trained", "trained_videos": 0,
                                            "reason": "Fixed A0 baseline has no learning stage"})
            return
        for index, task in enumerate(tasks):
            current, following = f"A{index}", f"A{index+1}"
            if (run / "checkpoints" / following).exists():
                verify(run / "checkpoints" / following)
                continue
            write_json(run / "state.json", {"status": "training", "active": task["id"], "version": current})
            execute_task(run, protocol, task, current, "train")
            workspace = run / "train" / current / task["id"]
            policy, history, catalog = learn(run, workspace, following, run / "checkpoints" / current, config)
            freeze(run, following, policy, parent=current, history=history, catalog=catalog)
            write_json(run / "state.json", {"status": "training", "trained_videos": index+1})
        write_json(run / "state.json", {"status": "trained", "trained_videos": len(tasks)})


def test(run):
    from src.io import finite
    run = Path(run)
    with lock(run):
        protocol = load(run)
        state = read_json(run / "state.json")
        if state["status"] not in {"trained", "testing", "complete"}:
            raise ValueError("Complete training before held-out evaluation")
        if not any(task["split"] == "test" for task in protocol["tasks"]):
            raise ValueError("This manifest has no held-out test videos")
        versions = protocol["test_versions"]
        # Verify every requested version before any held-out reconstruction starts.
        for version in versions:
            verify(run / "checkpoints" / version)
        validation = [task for task in protocol["tasks"] if task["split"] == "validation"]
        selection_file = run / "selection.json"
        if not selection_file.exists():
            selected = None
            if validation:
                scores = []
                for version in versions:
                    readings = [execute_task(run, protocol, task, version, "validation") for task in validation]
                    metric = protocol["config"]["baseline"]["feedback_metric"]
                    values = [row["metrics"].get(metric) for row in readings]
                    if not all(finite(value) for value in values):
                        raise ValueError("Validation requires matched, finite objective scores for all videos")
                    scores.append((sum(values)/len(values), version))
                selected = max(scores, key=lambda item: (item[0], -int(item[1][1:])))[1]
            write_json(selection_file, {"AK": selected, "source": "validation" if selected else "fixed_checkpoints",
                                        "versions": versions, "test_scores_used": False})
        for version in versions:
            for task in [item for item in protocol["tasks"] if item["split"] == "test"]:
                write_json(run / "state.json", {"status": "testing", "version": version, "active": task["id"]})
                execute_task(run, protocol, task, version, "test")
        write_json(run / "state.json", {"status": "complete"})
