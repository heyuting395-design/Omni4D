"""Validate visual judgments against the delivered video and report calibration."""
from collections import defaultdict
import math
from pathlib import Path

from src.io import file_hash, finite, read_json

DIMENSIONS = ("semantic_similarity", "trajectory_2d", "dynamic_overlap", "interaction")
TARGETS = {"semantic_similarity": ("semantic_dinov3",), "trajectory_2d": ("track2d_dtw",),
           "dynamic_overlap": ("dynamic_iou", "dynamic_recall")}


def collect(workspace):
    workspace = Path(workspace)
    path = workspace / "self_evaluation.json"
    if not path.is_file():
        return {"status": "missing"}
    try:
        record = read_json(path)
        if not isinstance(record, dict) or not isinstance(record.get("scores"), dict):
            return {"status": "invalid_record"}
        if record.get("video_sha256") != file_hash(workspace / "world/render.mp4"):
            return {"status": "stale_video"}
        if any(not finite(record.get("scores", {}).get(key)) or not 0 <= record["scores"][key] <= 1
               for key in DIMENSIONS):
            return {"status": "invalid_scores"}
        return {"status": "valid", "record": record}
    except (ValueError, OSError, TypeError):
        return {"status": "invalid_record"}


def correlation(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx, vy = sum((x-mx)**2 for x in xs), sum((y-my)**2 for y in ys)
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / math.sqrt(vx*vy) if vx and vy else None


def ranks(values):
    return [1 + sum(x < value for x in values) + (sum(x == value for x in values)-1)/2
            for value in values]


def assessment_pairs(rows):
    """Keep the candidate identity and missing judgments for offline analysis."""
    for row in rows:
        assessment = row.get("self_evaluation") or {}
        status = assessment.get("status", "missing")
        scores = assessment["record"]["scores"] if status == "valid" else {}
        for dimension, targets in TARGETS.items():
            for target in targets:
                yield {
                    "split": row["split"], "version": row["version"],
                    "task_id": row["task_id"], "candidate": row.get("candidate", "candidate_000"),
                    "status": status, "dimension": dimension, "target": target,
                    "prediction": scores.get(dimension), "measured": row["metrics"].get(target),
                }


def calibration(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        x, y = pair["prediction"], pair["measured"]
        if finite(x) and finite(y):
            key = tuple(pair[name] for name in ("split", "version", "dimension", "target"))
            groups[key].append((x, y))
    result = []
    for key, samples in sorted(groups.items()):
        xs, ys = zip(*samples)
        result.append(dict(zip(("split", "version", "dimension", "target"), key),
                           n_candidates=len(samples), pearson=correlation(xs, ys),
                           spearman=correlation(ranks(xs), ranks(ys))))
    return result
