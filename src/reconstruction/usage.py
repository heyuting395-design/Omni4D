"""Read cumulative Codex token events once per session, without double counting."""
import json
from pathlib import Path

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def collect(root):
    sessions = {}
    for path in Path(root).rglob("rollout-*.jsonl"):
        session, latest = None, None
        for line in path.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            payload = event.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            if event.get("type") == "session_meta":
                session = payload.get("id") or payload.get("session_id")
            if event.get("type") == "event_msg" and payload.get("type") == "token_count":
                usage = (payload.get("info") or {}).get("total_token_usage") or {}
                if all(type(usage.get(k)) is int and usage[k] >= 0 for k in FIELDS):
                    latest = {key: usage[key] for key in FIELDS}
        if session and latest:
            previous = sessions.get(session)
            if previous is None or latest["input_tokens"] + latest["output_tokens"] > previous["input_tokens"] + previous["output_tokens"]:
                sessions[session] = latest
    if not sessions:
        return {**dict.fromkeys(FIELDS), "total_tokens": None, "usage_status": "missing"}
    result = {key: sum(row[key] for row in sessions.values()) for key in FIELDS}
    return {**result, "total_tokens": result["input_tokens"] + result["output_tokens"],
            "usage_status": "reported", "sessions": len(sessions)}
