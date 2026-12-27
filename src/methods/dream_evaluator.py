"""Dream-RSI evaluator hook: expose only predeclared internal feedback."""
import json
from pathlib import Path


def evaluate(program_path):
    # The archived entry is not rebuilt here; reconstruction already ran once.
    node = Path(program_path).resolve().parent.parent
    record = json.loads((node / "feedback.json").read_text())
    return {"combined_score": record["score"], "feedback_metric": record["metric"]}
