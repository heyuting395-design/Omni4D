"""Within-video refinement gains and candidate-budget learning efficiency."""
from pathlib import Path

from src.io import finite, read_json


def analyze(workspace, metric, budget, threshold):
    workspace = Path(workspace)
    nodes = []
    for path in workspace.glob("explore_b*/attempt_*/meta.json"):
        meta = read_json(path)
        feedback_path = path.parent / "feedback.json"
        result_path = path.parent / "outer_metrics.json"
        nodes.append({"meta": meta, "feedback": read_json(feedback_path) if feedback_path.is_file() else {},
                      "result": read_json(result_path) if result_path.is_file() else {}})
    nodes.sort(key=lambda item: (item["meta"].get("created_at", ""), item["meta"]["id"]))
    by_id = {node["meta"]["id"]: node for node in nodes}
    improvements = []
    best, area, first, reached = None, 0.0, None, None
    failures = 0
    for index, node in enumerate(nodes, 1):
        if index > budget:
            raise ValueError("Recorded candidate count exceeds the declared budget")
        area += best if best is not None else 0.0
        score = node["feedback"].get("score")
        if finite(score):
            first = score if first is None else first
            best = max(score, best) if best is not None else score
            if score >= threshold and reached is None:
                reached = index
        else:
            failures += 1
        parent = by_id.get(node["meta"].get("parent_id"))
        for key, value in node["result"].get("metrics", {}).items():
            previous = parent["result"].get("metrics", {}).get(key) if parent else None
            if finite(value) and finite(previous):
                improvements.append({"node": node["meta"]["id"], "parent": parent["meta"]["id"],
                                     "metric": key, "delta_vs_parent": value-previous,
                                     "improvement_vs_parent": previous-value if key == "depth_error" else value-previous})
    if best is not None:
        area += (budget-len(nodes))*best
    return {"metric": metric, "attempted_candidates": len(nodes), "failed_candidates": failures,
            "failure_rate": failures/len(nodes) if nodes else None,
            "first_score": first, "best_score": best,
            "within_video_gain": best-first if best is not None and first is not None else None,
            "candidates_to_threshold": reached, "threshold": threshold,
            "candidate_aulc": area/budget if best is not None else None,
            "aulc_convention": "left-continuous best score; zero before first reveal; fixed candidate horizon",
            "parent_improvements": improvements}
