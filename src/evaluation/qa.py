"""Independent video QA using frozen reference windows; never send the answers."""
from __future__ import annotations

import base64
from collections import defaultdict
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from src.io import file_hash, read_json, write_json

PROMPT = ("Judge only the visible reconstruction in the ordered images. Use the evidence window "
          "to answer the question; overview images supply context. Do not infer an event from "
          "physical plausibility. Answer Missing if a named object is absent, No if the event "
          "does not occur, and Unknown if visibility is insufficient. Return a JSON object with "
          "answer (Yes, No, Missing, or Unknown) and reason (brief visual evidence).")


def scored_questions(qa):
    included, excluded = [], defaultdict(int)
    for question in qa["questions"]:
        if question.get("decision") == "delete":
            excluded["deleted"] += 1
        elif question.get("answer") == "Unobservable":
            excluded["reference_unobservable"] += 1
        elif question.get("answer") not in {"Yes", "No"}:
            excluded["unlabelled"] += 1
        elif question.get("reviewed") is False:
            excluded["unreviewed"] += 1
        else:
            included.append(question)
    return included, dict(excluded)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["ground_truth"]].append(row)
    correct = sum(r.get("prediction") == r["ground_truth"] for r in rows)
    unresolved = sum(r.get("prediction") in {None, "Unknown"} for r in rows)
    per_class = {key: sum(r.get("prediction") == key for r in values) / len(values)
                 for key, values in groups.items()}
    return {"questions": len(rows), "unknown": unresolved,
            "qa_accuracy": correct / len(rows) if rows else None,
            "qa_accuracy_upper_bound": (correct + unresolved) / len(rows) if rows else None,
            "qa_balanced_accuracy": sum(per_class.values()) / len(per_class) if per_class else None,
            "per_class_accuracy": per_class,
            "status": "complete" if rows and not unresolved else "needs_review"}


def request_payload(question, video, pts, model):
    import cv2
    import numpy as np
    if not 0 <= question["start"] <= question["end"] < len(pts):
        raise ValueError("QA evidence window is outside the frozen reference timeline")
    capture = cv2.VideoCapture(str(video))
    try:
        if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(pts):
            raise ValueError("Candidate and QA reference frame counts differ")
        content = [{"type": "text", "text": PROMPT + "\nQuestion: " + question["text"]}]
        groups = {"Overview": np.linspace(0, len(pts) - 1, min(8, len(pts)), dtype=int),
                  "Evidence window": np.linspace(question["start"], question["end"],
                      min(32, question["end"] - question["start"] + 1), dtype=int)}
        for name, indices in groups.items():
            content.append({"type": "text", "text": name})
            for index in sorted(set(map(int, indices))):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read QA frame {index}")
                height, width = frame.shape[:2]
                scale = min(1, 1280 / width)
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
                views = [frame]
                if name == "Evidence window" and question.get("roi"):
                    x0, y0, x1, y1 = question["roi"]
                    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                        raise ValueError("QA ROI must be normalized to [0,1]")
                    h, w = frame.shape[:2]
                    views.append(frame[int(y0*h):int(y1*h), int(x0*w):int(x1*w)])
                content.append({"type": "text", "text": f"Frame {index}, reference time {pts[index]:.6f}s"})
                for view in views:
                    if not view.size:
                        raise ValueError("Empty QA image or crop")
                    encoded = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                    content.append({"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(encoded).decode()}})
        return {"model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": 512, "response_format": {"type": "json_object"}}
    finally:
        capture.release()


def evaluate(qa_path, video, judge, output):
    qa = read_json(qa_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not judge.get("enabled"):
        return {"status": "disabled", "qa_accuracy": None, "qa_balanced_accuracy": None}
    base = os.environ[judge["api_base_env"]].rstrip("/")
    key = os.environ[judge["api_key_env"]]
    rows = []
    questions, excluded = scored_questions(qa)
    for question in questions:
        row = {"id": question["id"], "ground_truth": question["answer"], "prediction": None}
        try:
            payload = request_payload(question, video, qa["pts"], judge["name"])
            request = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
            with urlopen(request, timeout=180) as response:
                raw = json.load(response)
            write_json(output / (question["id"] + ".json"), raw)
            text = raw["choices"][0]["message"]["content"].strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]
            verdict = json.loads(text)
            if verdict.get("answer") not in {"Yes", "No", "Missing", "Unknown"}:
                raise ValueError("Invalid judge answer")
            row.update(prediction=verdict["answer"], reason=verdict.get("reason"), usage=raw.get("usage"))
        except Exception as error:
            row["error"] = type(error).__name__ + ": " + str(error)
        rows.append(row)
    result = {**summarize(rows), "rows": rows, "excluded_reference_questions": excluded,
              "reference_answers_sent": False,
              "protocol": "fixed-reference-window-vqa-v1", "candidate_sha256": file_hash(video),
              "qa_sha256": file_hash(qa_path)}
    write_json(output / "result.json", result)
    usages = [row.get("usage") or {} for row in rows]
    usage = {}
    for field, api_field in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens")):
        values = [item.get(api_field) for item in usages]
        usage[field] = sum(values) if values and all(type(value) is int for value in values) else None
    write_json(output / "usage.json", usage | {"questions": len(rows), "usage_status": "reported" if usage["total_tokens"] is not None else "missing"})
    return result
