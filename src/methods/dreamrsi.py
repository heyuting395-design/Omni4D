"""Bridge native reconstructions to official Dream-RSI exploration and learning."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import sys
import time

from src.config import ROOT
from src.evaluation.benchmark.checkpoint import verify
from src.io import finite, read_json, write_csv, write_json
from src.reconstruction.runner import provider_home
from src.reconstruction.usage import collect
from .four_d_codebench import candidate

SOURCE = ROOT / "thirdparty/dreamrsi"


def activate():
    if not (SOURCE / "dream_rsi/env/runner.py").is_file():
        raise FileNotFoundError("Install pinned thirdparty dependencies first")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))


@contextmanager
def learning_environment(folder, config):
    """Keep the upstream learner's model and provider fixed across all stages."""
    previous = dict(os.environ)
    home = Path(folder) / "provider"
    if not home.exists():
        provider_home(home, config["model"])
    os.environ.update(CODEX_HOME=str(home), CODEX_MODEL=config["model"]["name"], CODEX_PLAIN_EXEC="1",
                      CODEX_EXEC_TIMEOUT_SEC=str(config["baseline"]["timeout_sec"]),
                      CODEX_EXTRA_ARGS="--sandbox workspace-write --skip-git-repo-check --disable memories --disable external_agent_memory_import --disable plugins --disable remote_plugin",
                      PYTHONPATH=os.pathsep.join((str(SOURCE), str(ROOT))),
                      PYTHONDONTWRITEBYTECODE="1", DRSI_DIRECTION_EXTRACT_WORKERS="1")
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


class VideoAgent:
    """One exploration node equals one budgeted reconstruction and outer score."""
    name = "4dcodebench"

    def __init__(self, task, config, history):
        self.task, self.config, self.history = task, config, history

    def run(self, *, workspace, node_dir, log_dir, prompt, **kwargs):
        from dream_rsi.agents.base import AgentResult
        from dream_rsi.exploration.store import NodeStore
        metadata = read_json(node_dir / "meta.json")
        parent = None
        if metadata.get("parent_id"):
            parent_node = NodeStore(workspace).get_node_dir(metadata["parent_id"])
            parent = parent_node / "artifact/solution"
            if not parent.is_dir():
                return AgentResult(status="failed", message="Parent solution is unavailable")
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "exploration_prompt.txt").write_text(prompt)
        try:
            result = candidate(self.task, node_dir / "reconstruction", self.config,
                               parent=parent, history=self.history)
            metric = self.config["baseline"]["feedback_metric"]
            score = result["metrics"].get(metric)
            if not finite(score):
                raise ValueError(f"Declared internal feedback is unavailable: {metric}")
            write_json(node_dir / "feedback.json", {"metric": metric, "score": score})
            write_json(node_dir / "outer_metrics.json", result)
            artifact = node_dir / "artifact"
            artifact.mkdir(exist_ok=True)
            shutil.copytree(node_dir / "reconstruction/workspace/solution", artifact / "solution")
            (artifact / "program.py").write_text(
                'from pathlib import Path\nimport subprocess\n\n'
                'if __name__ == "__main__":\n'
                '    subprocess.run(["bash", "build.sh"], cwd=Path(__file__).parent / "solution", check=True)\n')
            excerpts = []
            remaining = 14000
            for source in sorted((artifact / "solution").rglob("*.py")):
                text = source.read_text(errors="replace")[:remaining]
                excerpts.append(f"\n{source.relative_to(artifact)}\n```python\n{text}\n```\n")
                remaining -= len(text)
                if remaining <= 0:
                    break
            (node_dir / "proposal.md").write_text("Programmatic scene reconstruction.\n" + "".join(excerpts))
            return AgentResult(status="ok")
        except Exception as error:
            write_json(node_dir / "failure.json", {"type": type(error).__name__, "message": str(error)})
            return AgentResult(status="failed", message=str(error))


def run(task, folder, checkpoint, config):
    activate()
    from dream_rsi.env.runner import run_live
    from dream_rsi.exploration.config import ExploreConfig
    from dream_rsi.orchestrate import write_live_cycle_manifest
    from dream_rsi.policy.load import load_policy

    checkpoint, folder = Path(checkpoint), Path(folder)
    verify(checkpoint)
    folder.mkdir(parents=True, exist_ok=False)
    baseline = config["baseline"]
    history = (checkpoint / "history.md").read_text() if (checkpoint / "history.md").exists() else ""
    problem = folder / "video_task.txt"
    problem.write_text("Reconstruct a dynamic scene using the native 4DCodeBench world contract.\n")
    policy_file = checkpoint / "policy.py"
    policy = load_policy(policy_file, config={"max_width": baseline["width"], "max_refine": baseline["refine"]})
    (folder / "policy").mkdir()
    shutil.copyfile(policy_file, folder / "policy/method.py")
    with learning_environment(folder, config):
        explored = run_live(folder, VideoAgent(task, config, history), policy=policy,
                            config=ExploreConfig(problem=problem, evaluator=Path(__file__).with_name("dream_evaluator.py"),
                                                 eval_python=sys.executable), budget=baseline["candidate_budget"],
                            max_width=baseline["width"], max_refine=baseline["refine"],
                            max_workers=1, direction_mode="off")
        write_live_cycle_manifest(folder, cycle=0, policy_source=str(policy_file), policy=policy, run=explored,
                                  max_workers=1, max_width=baseline["width"], max_refine=baseline["refine"],
                                  max_steps=baseline["candidate_budget"])
    results = []
    for path in sorted(folder.glob("explore_b*/attempt_*/feedback.json")):
        feedback = read_json(path)
        results.append((feedback["score"], path.parent))
    if not results:
        raise RuntimeError(f"No scored Dream-RSI candidate: {folder}")
    score, selected = max(results, key=lambda item: (item[0], str(item[1])))
    write_json(folder / "selected.json", {"candidate": str(selected.relative_to(folder)),
                                          "internal_score": score, "metric": baseline["feedback_metric"],
                                          "candidate_count": len(results)})
    result = read_json(selected / "outer_metrics.json")
    write_json(folder / "result.json", result)
    verify(checkpoint)
    return result


def learn(run_root, workspace, following, checkpoint, config):
    activate()
    from dream_rsi.agents import load_agent
    from dream_rsi.learning.allocate import allocate_learning_workspace, refresh_learning_baseline_preset
    from dream_rsi.learning.discover import DiscoverConfig, run_discover_sync
    from dream_rsi.learning.directions.summarize import run_direction_summary
    from dream_rsi.learning.trace_pool import append_trace, write_pool_manifest
    from dream_rsi.orchestrate import _discover_ok

    run_root, workspace = Path(run_root), Path(workspace)
    pool = run_root / "replay"
    trace = append_trace(pool, following, workspace / "raw_scores.json")
    if trace is None:
        raise RuntimeError("Exploration did not export a replay trace")
    write_pool_manifest(pool)
    learning = run_root / "learning" / following
    summary_root = run_root / "summaries" / following
    summary_root.mkdir(parents=True, exist_ok=True)
    history, catalog = "", None
    with learning_environment(summary_root, config):
        if config["baseline"].get("history"):
            directions = workspace / "directions"
            directions.mkdir(exist_ok=True)
            if (Path(checkpoint) / "directions.json").is_file():
                shutil.copyfile(Path(checkpoint) / "directions.json", directions / "current.json")
            started = time.monotonic()
            summary = run_direction_summary(workspace, load_agent("codex"), cycle=int(following[1:]), task="video reconstruction")
            write_json(summary_root / "result.json", summary.to_dict())
            write_json(summary_root / "usage.json", {**collect(summary_root / "provider"),
                                                     "wall_seconds": time.monotonic() - started})
            if not summary.ok:
                raise RuntimeError(f"Training history summarization failed: {summary.error}")
            catalog = Path(summary.catalog_path)
            # The agent receives mechanism descriptions, not scalar outcomes or raw feedback.
            descriptions = []
            for item in read_json(catalog).get("directions", []):
                text = str(item.get("description", ""))
                if not re.search(r"score|reward|accuracy|metric|benchmark", text, re.IGNORECASE):
                    descriptions.append("- " + text)
            history = "\n".join(descriptions)
    allocate_learning_workspace(workspace, dest=learning)
    refresh_learning_baseline_preset(learning, overrides={"max_width": config["baseline"]["width"],
                                                        "max_refine": config["baseline"]["refine"]})
    shutil.copytree(pool, learning / "trace_pool", dirs_exist_ok=True)
    feedback = []
    for path in (run_root / "train").glob("A*/*/row.json"):
        row = read_json(path)
        feedback.append({"task": row["task_id"], "version": row["version"], **row["metrics"]})
    write_csv(learning / "train_metrics.csv", feedback)
    prompt = learning / "dream_rsi/prompts/heuristic_proposer.txt"
    with prompt.open("a") as handle:
        handle.write("\nInspect train_metrics.csv for training-only reconstruction feedback. "
                     "Policy promotion still uses the declared replay objective.\n")
    started = time.monotonic()
    with learning_environment(learning, config):
        discovered = run_discover_sync(DiscoverConfig(learning_root=learning, agent="codex",
            rounds=config["baseline"]["learning_rounds"], retry_rounds=1, max_retry_batches=1,
            evaluate_incumbent=True, max_workers=1, stream=False, eval_timeout_sec=300))
    write_json(learning / "usage.json", {**collect(learning / "provider"), "wall_seconds": time.monotonic()-started})
    if not _discover_ok(discovered):
        raise RuntimeError(f"No replay-qualified policy was selected: {learning}")
    return Path(discovered["method_file"]), history, catalog
