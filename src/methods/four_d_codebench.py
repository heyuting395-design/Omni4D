"""Fixed single-video baseline: one fresh session per video, no learned assets."""
from pathlib import Path

from src.evaluation.reconstruction import evaluate
from src.evaluation.self_evaluation import collect
from src.io import read_json, write_json
from src.reconstruction.runner import reconstruct


def candidate(task, folder, config, *, parent=None, history=""):
    folder = Path(folder)
    workspace = reconstruct(task, folder, config, parent=parent, history=history)
    assessment = collect(workspace)
    write_json(folder / "self_evaluation.json", assessment)
    agent_qa = None
    if config["baseline"].get("agent_qa"):
        from src.evaluation.agent_qa import evaluate as evaluate_agent
        agent_qa = evaluate_agent(task, folder, config)
    evaluation = evaluate(task, folder, config)
    if agent_qa:
        evaluation["metrics"]["agent_qa_accuracy"] = agent_qa["agent_qa_accuracy"]
    result = {"metrics": evaluation["metrics"], "evaluation_status": evaluation["status"],
              "usage": read_json(folder / "usage.json"), "self_evaluation": assessment}
    write_json(folder / "result.json", result)
    return result


def run(task, folder, checkpoint, config):
    # The same A0 is used on every task. Training does not update this baseline.
    folder = Path(folder)
    result = candidate(task, folder / "candidate_000", config)
    write_json(folder / "selected.json", {"candidate": "candidate_000", "candidate_count": 1})
    write_json(folder / "result.json", result)
    return result
