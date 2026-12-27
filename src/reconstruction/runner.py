"""Launch one fresh coding-agent session with the native 4DCodeBench task."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from src.config import ROOT
from src.io import write_json
from src.process import run_logged
from .usage import collect

UPSTREAM = ROOT / "thirdparty" / "4dcodebench"


def provider_home(home, model):
    """Create provider-only configuration; no skills, memories, or old sessions."""
    home.mkdir(parents=True, exist_ok=False)
    base = os.environ.get(model["api_base_env"])
    if not base or not os.environ.get(model["api_key_env"]):
        raise ValueError("Set the model API base URL and key environment variables")
    config = (f'model = {json.dumps(model["name"])}\n'
              f'model_reasoning_effort = {json.dumps(model.get("effort", "high"))}\nmodel_provider = "omni4d"\n'
              '[model_providers.omni4d]\nname = "Omni4D experiment provider"\n'
              f'base_url = {json.dumps(base)}\nenv_key = {json.dumps(model["api_key_env"])}\n'
              'wire_api = "responses"\n')
    (home / "config.toml").write_text(config, encoding="utf-8")
    (home / "config.toml").chmod(0o600)


def prepare_context(folder, workspace, video, public, baseline, history):
    context = folder / "task"
    context.mkdir()
    values = {"task": str(context), "video": str(video), "world": str(workspace / "world"),
              "solution": str(workspace / "solution")}
    for source in (UPSTREAM / "harness/agent_context").glob("*.md"):
        text = source.read_text(encoding="utf-8")
        text = text.replace("/workspace", str(workspace)).replace("/input/reference.mp4", str(video))
        for key, value in values.items():
            text = text.replace("{{paths." + key + "}}", value)
        (context / source.name).write_text(text, encoding="utf-8")
    task = context / "TASK.md"
    text = task.read_text()
    text += (f"\nUse only the assigned video: {video}. Work in {workspace}.\n"
             f"The session stops after {baseline['max_completed_reconstructions']} valid complete worlds. "
             "Failed builds and partial previews do not consume this completion quota.\n")
    if history:
        text += "\nFrozen reconstruction guidance from training:\n" + history + "\n"
    if baseline.get("visual_self_evaluation"):
        text += ("\nBefore publishing each complete world, visually compare it with the reference. "
                 "Write self_evaluation.json in the workspace with keys video_sha256 (SHA256 of "
                 "world/render.mp4), scores (semantic_similarity, trajectory_2d, dynamic_overlap, "
                 "interaction; each in [0,1]), and evidence (brief timestamped observations). "
                 "These are your visual judgments. You cannot access external evaluator scores.\n")
    task.write_text(text, encoding="utf-8")
    public.mkdir()
    for name in ("checker", "config"):
        (public / name).mkdir()
    for source in (UPSTREAM / "checker").glob("*.py"):
        shutil.copyfile(source, public / "checker" / source.name)
    for name in ("__init__.py", "world.py"):
        shutil.copyfile(UPSTREAM / "config" / name, public / "config" / name)
    (public / "checker/paths.py").write_text(
        'from pathlib import Path\n'
        f'WORKSPACE_DIR = Path({str(workspace)!r})\nWORLD_DIR = WORKSPACE_DIR / "world"\n'
        'SOLUTION_DIR = WORKSPACE_DIR / "solution"\nSOLUTION_ENTRYPOINT = SOLUTION_DIR / "build.sh"\n'
        f'VIDEO_PATH = Path({str(video)!r})\nHOME_DIR = Path.home()\n')
    return task


def reconstruct(task, folder, config, *, parent=None, history=""):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    model, baseline = config["model"], config["baseline"]
    workspace = folder / "workspace"
    workspace.mkdir()
    if parent:
        shutil.copytree(parent, workspace / "solution")
    docker = model["backend"] == "docker"
    home, public = folder / "session", folder / "public"
    # Prepare host files using the paths visible inside the selected environment.
    agent_workspace = Path("/workspace") if docker else workspace
    agent_video = Path("/input/reference.mp4") if docker else Path(task["video"])
    task_path = prepare_context(folder, agent_workspace, agent_video, public, baseline, history)
    with task_path.open("a") as task_file:
        task_file.write(f"\nPython: {model.get('python', 'python') if not docker else 'python'}. "
                        f"Blender: {model.get('blender', 'blender') if not docker else 'blender'}. "
                        f"Assigned GPU: {model.get('gpu', '0')}; CUDA tools see it as cuda:0.\n")
    if docker:
        text = task_path.read_text().replace(str(folder / "task"), "/task")
        task_path.write_text(text)
        agent_task = Path("/task/TASK.md")
    else:
        agent_task = task_path
    provider_home(home, model)
    env = os.environ.copy()
    for name in ("CODEX_THREAD_ID", "CODEX_PARENT_THREAD_ID"):
        env.pop(name, None)
    env["CUDA_VISIBLE_DEVICES"] = str(model.get("gpu", "0"))
    env["CODEX_HOME"] = "/session" if docker else str(home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = "/opt/omni4d:/opt/public" if docker else os.pathsep.join((str(ROOT), str(public)))
    if not docker:
        executable = model.get("python", sys.executable)
        if "/" in executable:
            env["PATH"] = str(Path(executable).parent) + os.pathsep + env.get("PATH", "")
        if "/" in model.get("blender", "blender"):
            env["PATH"] = str(Path(model["blender"]).parent) + os.pathsep + env.get("PATH", "")
    python = "python" if docker else model.get("python", sys.executable)
    command = [python, "-m", "src.reconstruction.budget", "--world", str(agent_workspace / "world"),
               "--reference", str(agent_video), "--report", str(agent_workspace / "completions.jsonl"),
               "--limit", str(baseline["max_completed_reconstructions"]),
               "--timeout", str(baseline["timeout_sec"]), "--", "codex", "exec",
               "--model", model["name"], "-c", "model_reasoning_effort=" + json.dumps(model.get("effort", "high")),
               "--disable", "plugins", "--disable", "remote_plugin", "--disable", "memories",
               "--disable", "external_agent_memory_import", "--skip-git-repo-check",
               "--sandbox", "workspace-write", "-C", str(agent_workspace), "--json",
               f"Read {agent_task} and complete the reconstruction. "
               + ("Refine the existing solution for this same video." if parent else "")]
    container = "omni4d-agent-" + uuid.uuid4().hex[:12]
    if docker:
        command = ["docker", "run", "--rm", "--name", container, "--gpus", f"device={model.get('gpu', '0')}",
                   "--shm-size", "8g", "-e", model["api_key_env"], "-e", "CODEX_HOME", "-e", "PYTHONPATH",
                   "-e", "PYTHONDONTWRITEBYTECODE",
                   "-v", f"{workspace}:/workspace", "-v", f"{folder / 'task'}:/task:ro",
                   "-v", f"{Path(task['video']).resolve()}:/input/reference.mp4:ro",
                   "-v", f"{home}:/session", "-v", f"{public}:/opt/public:ro",
                   "-v", f"{ROOT / 'src'}:/opt/omni4d/src:ro", "-w", "/workspace",
                   model["agent_image"], *command]
    started = time.monotonic()
    try:
        returncode = run_logged(command, folder / "agent.jsonl", env=env, cwd=workspace,
                                timeout=baseline["timeout_sec"] + 300)
    finally:
        if docker:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    usage = collect(home)
    usage.update(wall_seconds=time.monotonic() - started, returncode=returncode)
    completion_path = workspace / "completions.jsonl"
    events = [json.loads(line) for line in completion_path.read_text().splitlines()] if completion_path.exists() else []
    usage["completed_reconstructions"] = sum(e.get("event") == "completed" for e in events) if events else None
    write_json(folder / "usage.json", usage)
    if returncode:
        raise RuntimeError(f"Reconstruction exited {returncode}; inspect {folder / 'agent.jsonl'}")
    if not (workspace / "world/render.mp4").is_file() or not (workspace / "solution/build.sh").is_file():
        raise RuntimeError(f"Reconstruction did not deliver world/ and solution/: {workspace}")
    return workspace
