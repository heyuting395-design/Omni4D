"""Retrospective reference-video QA from a copied reconstruction session."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from src.io import file_hash, read_json, write_json
from src.process import run_logged
from src.reconstruction.usage import collect
from .qa import scored_questions, summarize


def evaluate(task, candidate, config):
    candidate = Path(candidate)
    annotation = Path(task["annotation"]) if task.get("annotation") else None
    if annotation is None or not (annotation / "qa.json").is_file():
        return {"status": "not_applicable", "agent_qa_accuracy": None}
    folder = candidate / "agent_qa"
    folder.mkdir()
    sources = sorted((candidate / "session").rglob("rollout-*.jsonl"), key=lambda p: p.stat().st_mtime_ns)
    if not sources:
        return {"status": "missing_session", "agent_qa_accuracy": None}
    source = sources[-1]
    original_hash = file_hash(source)
    session_id = json.loads(source.read_text().splitlines()[0])["payload"]["id"]
    qa = read_json(annotation / "qa.json")
    eligible, excluded = scored_questions(qa)
    if not eligible:
        return {"status": "not_applicable", "agent_qa_accuracy": None, "excluded_reference_questions": excluded}
    questions = [{"id": q["id"], "question": q["text"], "start_seconds": qa["pts"][q["start"]],
                  "end_seconds": qa["pts"][q["end"]]} for q in eligible]
    prompt = ("Reconstruction is complete. Answer about the ORIGINAL REFERENCE VIDEO using only your "
              "existing conversation. Do not use tools, read files, open images, or modify anything. "
              "If the context is insufficient, answer Unknown. Return JSON only: "
              '{"answers":[{"id":"question id","answer":"Yes|No|Missing|Unknown"}]}.\n'
              + json.dumps(questions, ensure_ascii=False))
    home = folder / "session"
    home.mkdir()
    shutil.copyfile(candidate / "session/config.toml", home / "config.toml")
    copied = home / source.relative_to(candidate / "session")
    copied.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, copied)
    prior_usage = collect(home)
    model = config["model"]
    docker = model["backend"] == "docker"
    output = Path("/qa") if docker else folder
    command = ["codex", "exec", "--sandbox", "read-only", "-c", 'approval_policy="never"',
               "-c", 'web_search="disabled"', "--skip-git-repo-check", "--json",
               "-o", str(output / "answer.json")]
    for feature in ("shell_tool", "unified_exec", "view_image", "image_generation", "plugins", "remote_plugin",
                    "memories", "external_agent_memory_import"):
        command.extend(("--disable", feature))
    command += ["resume", "--all", session_id, "-"]
    env = os.environ.copy()
    env["CODEX_HOME"] = "/qa/session" if docker else str(home)
    for key in ("CODEX_THREAD_ID", "CODEX_PARENT_THREAD_ID"):
        env.pop(key, None)
    container = "omni4d-qa-" + uuid.uuid4().hex[:12]
    if docker:
        command = ["docker", "run", "--rm", "-i", "--name", container,
                   "-e", model["api_key_env"], "-e", "CODEX_HOME", "-v", f"{folder}:/qa", "-w", "/qa",
                   model["agent_image"], *command]
    started = time.monotonic()
    result = {"status": "failed", "agent_qa_accuracy": None, "reference_answers_sent": False,
              "additional_images_sent": False, "source_session_sha256": original_hash,
              "excluded_reference_questions": excluded}
    try:
        code = run_logged(command, folder / "events.jsonl", input_text=prompt, cwd=folder, env=env, timeout=600)
        if code:
            raise RuntimeError(f"Agent QA exited {code}")
        for line in (folder / "events.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("item", {}).get("type") in {"command_execution", "file_change", "mcp_tool_call", "web_search"}:
                raise ValueError("Context-only QA used a tool")
        answers = read_json(folder / "answer.json")["answers"]
        expected = {q["id"] for q in questions}
        if len(answers) != len(expected) or {q["id"] for q in answers} != expected:
            raise ValueError("Agent QA must answer each question exactly once")
        predictions = {q["id"]: q["answer"] for q in answers}
        if any(answer not in {"Yes", "No", "Missing", "Unknown"} for answer in predictions.values()):
            raise ValueError("Invalid Agent QA answer")
        rows = [{"id": q["id"], "ground_truth": q["answer"], "prediction": predictions[q["id"]]}
                for q in eligible]
        summary = summarize(rows)
        result.update(status=summary["status"], agent_qa_accuracy=summary["qa_accuracy"], rows=rows)
    except Exception as error:
        result["error"] = type(error).__name__ + ": " + str(error)
    finally:
        if docker:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    if file_hash(source) != original_hash:
        raise ValueError("Retrospective QA changed the reconstruction session")
    usage = collect(home)
    for field in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens"):
        current, previous = usage.get(field), prior_usage.get(field)
        usage[field] = current-previous if current is not None and previous is not None and current >= previous else None
    write_json(folder / "usage.json", {**usage, "wall_seconds": time.monotonic()-started,
                                      "token_scope": "increment after the copied reconstruction session"})
    write_json(folder / "result.json", result)
    return result
