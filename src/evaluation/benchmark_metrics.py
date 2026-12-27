"""Paper Tables 2/3 and Figure 5, with explicit coverage requirements."""
from collections import defaultdict
from pathlib import Path

from src.io import finite, read_json, write_csv, write_json

VERSIONS = ("A0", "A7", "A15", "A22")
GROUPS = ("physical_changes", "multiple_objects", "temporal_detail", "spatial_detail")


def statistics(values):
    """Rows are scenes, columns are A0/A7/A15/A22; FVD supplies one cohort row."""
    if not values or any(len(row) != 4 or not all(finite(x) for x in row) for row in values):
        raise ValueError("Paper statistics require four finite scores for every scene")
    n = len(values)
    changes = [right - left for row in values for left, right in zip(row, row[1:])]
    return {"terminal_advantage": sum(row[-1] - row[0] for row in values) / n,
            "average_advantage": sum(value - row[0] for row in values for value in row[1:]) / (3 * n),
            "plasticity": sum(max(0, value) for value in changes) / (3 * n),
            "stability": -sum(max(0, -value) for value in changes) / (3 * n)}


def report(run, rows, protocol):
    run = Path(run)
    tasks = [task for task in protocol["tasks"] if task["split"] == "test"]
    expected = {task["id"] for task in tasks}
    indexed = defaultdict(dict)
    for row in rows:
        if row["split"] == "test":
            indexed[row["task_id"]][row["version"]] = row["metrics"]
    results = []
    for metric in ("dynamic_iou", "geophys_dinov3"):
        missing = [f"{version}/{task}" for task in sorted(expected) for version in VERSIONS
                   if not finite(indexed[task].get(version, {}).get(metric))]
        row = {"metric": metric, "aggregation": "scene_wise", "expected_videos": 40,
               "available_test_videos": len(expected), "missing_readings": len(missing)}
        if len(expected) == 40 and not missing:
            values = [[indexed[task][version][metric] for version in VERSIONS] for task in sorted(expected)]
            row.update(status="complete", **statistics(values))
        else:
            row.update(status="incomplete_40_scene_four_checkpoint_cohort")
        results.append(row)
    fvd_path = run / "scores/fvd.json"
    fvd = read_json(fvd_path) if fvd_path.is_file() else {}
    cohort = {item["version"]: item for item in fvd.get("results", [])}
    matched = (fvd.get("status") == "complete" and set(fvd.get("task_ids", [])) == expected
               and len(expected) == 40 and all(version in cohort and cohort[version]["n_videos"] == 40
               and finite(cohort[version].get("bounded_utility")) for version in VERSIONS))
    row = {"metric": "fvd_bounded_utility", "aggregation": "cohort", "expected_videos": 40,
           "available_test_videos": len(expected)}
    if matched:
        row.update(status="complete", **statistics([[cohort[version]["bounded_utility"] for version in VERSIONS]]))
    else:
        row.update(status="incomplete_40_scene_four_checkpoint_cohort")
    results.insert(0, row)
    write_csv(run / "scores/paper_rsi.csv", results)

    # Figure 5 uses four fixed sets of ten clips, not source-folder categories.
    groups = protocol.get("paper_psnr_groups")
    psnr = []
    if groups is not None:
        by_video = {task.get("video_id", task["id"]): task["id"] for task in tasks}
        if set(groups) != set(GROUPS):
            raise ValueError(f"Paper PSNR groups must be exactly {GROUPS}")
        for name, video_ids in groups.items():
            if len(video_ids) != 10 or len(set(video_ids)) != 10 or not set(video_ids) <= by_video.keys():
                raise ValueError(f"Paper PSNR group {name} must contain ten distinct held-out video IDs")
            for version in VERSIONS:
                values = [indexed[by_video[video]].get(version, {}).get("psnr_rgb_db_mean") for video in video_ids]
                complete = all(finite(value) for value in values)
                psnr.append({"group": name, "version": version, "n_videos": 10,
                             "available": sum(finite(value) for value in values),
                             "mean_psnr_db": sum(values) / 10 if complete else None,
                             "status": "complete" if complete else "incomplete"})
    write_csv(run / "scores/paper_psnr.csv", psnr)
    control = protocol.get("native_training_control")
    training = {row["task_id"]: row for row in rows if row["split"] == "train"}
    training_groups = []
    bounds = ((1, 3), (4, 7), (8, 10), (11, 15), (16, 18), (19, 22))
    if control is not None:
        order = protocol["training_order"]
        if len(order) != 22:
            raise ValueError("Paper training-group comparison requires 22 ordered scenes")
        for first, last in bounds:
            deltas = []
            for index in range(first - 1, last):
                task = order[index]
                row = training.get(task, {})
                value = row.get("metrics", {}).get("dynamic_iou")
                reference = control["readings"].get(task, {}).get("dynamic_iou")
                if (row.get("version") == f"A{index}" and finite(value) and finite(reference)):
                    deltas.append(value - reference)
            complete = len(deltas) == last - first + 1
            training_groups.append({"group": f"A{first}-A{last}", "n_videos": last - first + 1,
                                    "available": len(deltas), "control_model": control["model"],
                                    "mean_dynamic_iou_advantage": sum(deltas) / len(deltas) if complete else None,
                                    "status": "complete" if complete else "incomplete"})
    write_csv(run / "scores/paper_training_groups.csv", training_groups)
    status = {"rsi": results, "psnr_groups": "provided" if groups is not None else "missing_fixed_group_membership",
              "internal_evaluator_error": "requires_prediction_to_measurement_mapping",
              "training_group_control": ("provided" if control is not None
                                         else "requires_independent_native_Astra_training_reconstructions")}
    write_json(run / "scores/paper_status.json", status)
    return status
