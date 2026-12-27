"""Paired raw-metric gains, fixed-set learning curves, and complete stage costs."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random

from src.io import finite, read_json, write_csv, write_json
from .self_evaluation import assessment_pairs, calibration

METRICS = ("semantic_dinov3", "semantic_tips", "geophys_dinov3", "flow_distribution", "track2d_dtw",
           "depth_error", "uni3d_moge_scene", "uni3d_point_scene", "mesh_watertight", "mesh_manifold",
           "mesh_clean_faces", "mesh_no_self_intersection", "interpenetration", "dynamic_iou", "dynamic_recall",
           "scene_3d", "trajectory_dtw", "emd_step", "occupancy_dtw", "psnr_rgb_db_mean",
           "psnr_rgb_db_global_mse", "ssim_rgb_mean", "qa_accuracy", "qa_balanced_accuracy", "agent_qa_accuracy")


def mean(values):
    return sum(values)/len(values) if values else None


def confidence_interval(pairs, seed=0):
    # Resample original source groups, so related event crops are not independent.
    grouped = defaultdict(list)
    for row in pairs:
        grouped[row["source_group"]].append(row["improvement"])
    values = [mean(items) for items in grouped.values()]
    if len(values) < 2:
        return {"mean": mean(values), "ci_low": None, "ci_high": None, "source_groups": len(values)}
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return {"mean": mean(values), "ci_low": draws[49], "ci_high": draws[1949], "source_groups": len(values)}


def report(run):
    run = Path(run)
    rows = [read_json(path) for stage in ("train", "validation", "test")
            for path in sorted((run / stage).glob("A*/*/row.json"))]
    flat = [{key: value for key, value in row.items() if key not in {"metrics", "usage", "self_evaluation"}}
            | row["metrics"] for row in rows]
    write_csv(run / "scores/reconstruction.csv", flat)
    by_task = defaultdict(dict)
    for row in rows:
        if row["split"] == "test":
            by_task[row["task_id"]][row["version"]] = row
    pairs, groups = [], defaultdict(list)
    for task, versions in sorted(by_task.items()):
        if "A0" not in versions:
            continue
        initial = versions["A0"]
        for version, current in versions.items():
            if version == "A0":
                continue
            for metric in METRICS:
                left, right = initial["metrics"].get(metric), current["metrics"].get(metric)
                if not finite(left) or not finite(right):
                    continue
                raw_delta = right - left
                row = {"task_id": task, "source_group": current["source_group"], "version": version,
                       "evaluation_group": current["evaluation_group"], "category": current.get("category", "unspecified"), "metric": metric,
                       "A0": left, "Ak": right, "delta": raw_delta,
                       "improvement": -raw_delta if metric == "depth_error" else raw_delta}
                pairs.append(row)
                groups[(version, current["evaluation_group"], current.get("category", "unspecified"), metric)].append(row)
    summary = [dict(zip(("version", "evaluation_group", "category", "metric"), key), n_videos=len(values),
                    **confidence_interval(values)) for key, values in sorted(groups.items())]
    write_csv(run / "scores/paired_gains.csv", pairs)
    write_csv(run / "scores/transfer_summary.csv", summary)
    curves = []
    versions = sorted({v for values in by_task.values() for v in values}, key=lambda v: int(v[1:]))
    for metric in METRICS:
        matched = [task for task, values in by_task.items() if all(
            version in values and finite(values[version]["metrics"].get(metric)) for version in versions)]
        for version in versions:
            curves.append({"metric": metric, "version": version, "training_videos": int(version[1:]),
                           "matched_test_videos": len(matched),
                           "score": mean([by_task[task][version]["metrics"][metric] for task in matched])})
    write_csv(run / "scores/learning_curves.csv", curves)
    checkpoint_areas = []
    for metric in METRICS:
        points = [row for row in curves if row["metric"] == metric and finite(row["score"])]
        if len(points) < 2:
            continue
        horizon = points[-1]["training_videos"]-points[0]["training_videos"]
        if horizon:
            area = sum((right["training_videos"]-left["training_videos"])*(left["score"]+right["score"])/2
                       for left, right in zip(points, points[1:]))/horizon
            checkpoint_areas.append({"metric": metric, "checkpoint_auc_trapezoid": area,
                                     "matched_test_videos": points[0]["matched_test_videos"],
                                     "training_horizon": horizon})
    write_csv(run / "scores/checkpoint_auc.csv", checkpoint_areas)
    costs = []
    for stage in ("train", "validation", "test", "learning", "summaries"):
        for path in sorted((run / stage).rglob("usage.json")):
            parts = path.relative_to(run).parts
            cost_stage = ("agent_qa" if "agent_qa" in parts else "video_qa" if "qa" in parts
                          else "scoring" if path.parent.name == "evaluation" else stage)
            costs.append({"stage": cost_stage, "path": str(path.relative_to(run)), **read_json(path)})
    write_csv(run / "scores/costs.csv", costs)
    totals = []
    for stage in ("train", "validation", "test", "learning", "summaries", "agent_qa", "video_qa", "scoring"):
        items = [row for row in costs if row["stage"] == stage]
        row = {"stage": stage, "sessions_or_candidates": len(items)}
        for key in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_output_tokens",
                    "total_tokens", "wall_seconds", "completed_reconstructions"):
            values = [item.get(key) for item in items]
            row[key] = sum(values) if values and all(finite(value) for value in values) else None
        totals.append(row)
    write_csv(run / "scores/cost_summary.csv", totals)
    candidates = []
    for stage in ("train", "validation", "test"):
        for path in sorted((run / stage).glob("A*/*/explore_b*/attempt_*/outer_metrics.json")):
            parts = path.relative_to(run / stage).parts
            candidates.append({**read_json(path), "split": stage, "version": parts[0],
                               "task_id": parts[1], "candidate": "/".join(parts[2:-1])})
    judgments = list(assessment_pairs(candidates or rows))
    write_csv(run / "scores/self_evaluation_pairs.csv", judgments)
    write_csv(run / "scores/self_evaluation_calibration.csv", calibration(judgments))
    from .refinement import analyze
    protocol = read_json(run / "protocol.json")
    baseline = protocol["config"]["baseline"]
    refinements, parent_deltas = [], []
    for stage in ("train", "validation", "test"):
        for workspace in sorted((run / stage).glob("A*/*")):
            if not any(workspace.glob("explore_b*/attempt_*/meta.json")):
                continue
            reading = analyze(workspace, baseline["feedback_metric"], baseline["candidate_budget"],
                              baseline.get("success_threshold", 0.8))
            identity = {"split": stage, "version": workspace.parent.name, "task_id": workspace.name}
            parent_deltas.extend(identity | row for row in reading.pop("parent_improvements"))
            refinements.append(identity | reading)
    write_csv(run / "scores/refinement.csv", refinements)
    write_csv(run / "scores/parent_improvements.csv", parent_deltas)
    category_groups = defaultdict(list)
    for row in rows:
        for metric in METRICS:
            category_groups[(row["split"], row["version"], row.get("category", "unspecified"), metric)].append(row["metrics"].get(metric))
    category_summary = [dict(zip(("split", "version", "category", "metric"), key),
                             n_videos=len(values), available=sum(finite(x) for x in values),
                             mean=mean([value for value in values if finite(value)]))
                        for key, values in sorted(category_groups.items())]
    write_csv(run / "scores/category_summary.csv", category_summary)
    from .reuse import compute
    labels = run / "memory_labels.json"
    write_json(run / "scores/memory_metrics.json", compute(read_json(labels) if labels.is_file() else []))
    from .benchmark_metrics import report as benchmark_report
    paper_status = benchmark_report(run, rows, protocol)
    result = {"task_evaluations": len(rows), "paired_metric_readings": len(pairs),
              "paper_rsi_complete": all(row["status"] == "complete" for row in paper_status["rsi"]),
              "metric_policy": "Report raw metrics separately; unavailable values are never imputed",
              "learning_curve_policy": "Same test videos at every reported checkpoint; train tasks are excluded",
              "T2_on_off": "not_measured_without_independent_control", "mechanism_score": None}
    write_json(run / "scores/summary.json", result)
    return result
