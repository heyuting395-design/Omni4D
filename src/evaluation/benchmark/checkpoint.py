"""Freeze portable method assets and verify them before each held-out task."""
from pathlib import Path
import shutil

from src.io import identifier, read_json, tree_hashes, write_json


def freeze(run, version, policy, *, parent=None, history=None, catalog=None):
    target = Path(run) / "checkpoints" / identifier(version)
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(policy, target / "policy.py")
    if history:
        (target / "history.md").write_text(history, encoding="utf-8")
    if catalog:
        shutil.copyfile(catalog, target / "directions.json")
    record = {"version": version, "parent": parent, "files": tree_hashes(target)}
    write_json(target / "checkpoint.json", record)
    return target


def verify(target):
    target = Path(target)
    record = read_json(target / "checkpoint.json")
    actual = tree_hashes(target)
    actual.pop("checkpoint.json", None)
    if actual != record["files"]:
        raise ValueError(f"Frozen checkpoint changed: {target}")
    return record
