"""Validate ordered task manifests and reject source overlap between splits."""
from __future__ import annotations

from pathlib import Path

from src.config import path_value
from src.io import file_hash, identifier, read_json


def resolve(root, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_tasks(config):
    root = path_value(config["root"])
    document = read_json(config["manifest"])
    items = document["cases"] if isinstance(document, dict) else document
    if not isinstance(items, list) or not items:
        raise ValueError("Dataset manifest must contain a nonempty case list")
    catalog = read_json(config["catalog"]) if config.get("catalog") else None
    categories = {video: category for category, ids in catalog["categories"].items() for video in ids} if catalog else {}
    catalog_records = {row["video_id"]: row for row in catalog.get("videos", [])} if catalog else {}
    tasks, ids, groups, videos = [], set(), {}, {}
    used_videos = set()
    for item in items:
        task = dict(item)
        if catalog:
            video_id = task.get("video_id")
            if video_id not in categories:
                raise ValueError(f"Video is outside the declared dataset catalog: {video_id}")
            if video_id in used_videos:
                raise ValueError(f"Duplicate catalog video: {video_id}")
            used_videos.add(video_id)
            task["category"] = categories[video_id]
            record = catalog_records.get(video_id, {})
            if record.get("split") and task.get("split") != record["split"]:
                raise ValueError(f"Split differs from the fixed paper protocol: {video_id}")
            if record.get("source_group"):
                if record.get("source_group_basis") == "original_video_id" and task.get("source_group") and task["source_group"] != record["source_group"]:
                    raise ValueError(f"Source group differs from the recorded provenance: {video_id}")
                task.setdefault("source_group", record["source_group"])
            task.setdefault("id", video_id.replace("/", "_"))
            category_id, clip_id = video_id.split("/")
            fields = {"video_id": video_id, "category_id": category_id, "clip_id": clip_id}
            task.setdefault("video", catalog["layout"]["video"].format(**fields))
            default_annotation = catalog["layout"]["annotation"].format(**fields)
            if resolve(root, default_annotation).is_dir():
                task.setdefault("annotation", default_annotation)
        task["id"] = identifier(task["id"])
        if task["id"] in ids:
            raise ValueError(f"Duplicate task ID: {task['id']}")
        ids.add(task["id"])
        if task.get("split") not in {"train", "validation", "test"}:
            raise ValueError("Every task must have train, validation, or test split")
        if task.get("kind", "real") not in {"real", "synthetic"}:
            raise ValueError("Task kind must be real or synthetic")
        task.setdefault("kind", "real")
        if not isinstance(task.get("source_group"), str) or not task["source_group"]:
            raise ValueError("Every task needs an original-video source_group")
        task.setdefault("evaluation_group", "unspecified")
        task["video"] = str(resolve(root, task["video"]))
        task["video_sha256"] = file_hash(task["video"])
        if catalog and catalog_records.get(task["video_id"], {}).get("video_sha256") not in (None, task["video_sha256"]):
            raise ValueError(f"Video bytes differ from the catalog release: {task['video_id']}")
        for key in ("annotation", "reference_data"):
            if task.get(key):
                task[key] = str(resolve(root, task[key]))
                if not Path(task[key]).is_dir():
                    raise FileNotFoundError(task[key])
        if task.get("annotation"):
            annotation = Path(task["annotation"])
            export = annotation / "export" if (annotation / "export").is_dir() else annotation
            task["annotation"] = str(export)
            if catalog:
                record = catalog_records.get(task["video_id"], {})
                for name, key in (("qa.json", "qa_sha256"), ("dynamic_mask.npz", "mask_sha256")):
                    if record.get(key) and file_hash(export / name) != record[key]:
                        raise ValueError(f"Annotation differs from the catalog release: {task['video_id']}/{name}")
        elif catalog and catalog_records.get(task["video_id"], {}).get("has_dynamic_mask"):
            raise FileNotFoundError(f"Missing annotation directory for catalog video: {task['video_id']}")
        for value, seen in ((task["source_group"], groups), (task["video_sha256"], videos)):
            if value in seen and seen[value] != task["split"]:
                raise ValueError(f"A source or identical video crosses splits: {value}")
            seen[value] = task["split"]
        tasks.append(task)
    if catalog and config.get("require_full_catalog", True) and used_videos != set(categories):
        raise ValueError("Split file must assign all catalog videos; missing: " + ", ".join(sorted(set(categories)-used_videos)))
    if catalog and catalog.get("evolution_order"):
        actual_order = [task["video_id"] for task in tasks if task["split"] == "train"]
        if actual_order != catalog["evolution_order"]:
            raise ValueError("Training videos must follow the fixed A1 through A22 evolution order")
    return tasks


def verify_videos(tasks):
    for task in tasks:
        if file_hash(task["video"]) != task["video_sha256"]:
            raise ValueError(f"Frozen video changed: {task['id']}")
