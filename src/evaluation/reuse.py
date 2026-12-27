"""Optional reviewed memory-operation metrics; missing labels stay unknown."""


def compute(rows):
    fields = ("write_correct", "recall_correct", "relevant", "retrieved", "correct_application",
              "update_correct", "polluted", "far_transfer_correct")
    for row in rows:
        if any(row.get(key) is not None and type(row[key]) is not bool for key in fields):
            raise ValueError("Memory review labels must be boolean or null")
    populations = {name: [r for r in rows if r.get("opportunity") == name]
                   for name in ("write", "recall", "update", "far_transfer")}
    def rate(key, values):
        labels = [r.get(key) for r in values]
        return sum(labels)/len(labels) if labels and all(type(x) is bool for x in labels) else None
    writes, recalls = populations["write"], populations["recall"]
    result = {"write_precision": rate("write_correct", writes),
              "recall_accuracy": rate("recall_correct", recalls),
              "autonomous_reuse_rate": rate("correct_application", recalls),
              "update_correctness": rate("update_correct", populations["update"]),
              "memory_pollution_rate": rate("polluted", writes),
              "far_transfer_success_rate": rate("far_transfer_correct", populations["far_transfer"]),
              "retrieval_precision": rate("relevant", [r for r in recalls if r.get("retrieved") is True])
                  if all(type(r.get("retrieved")) is bool for r in recalls) else None,
              "denominators": {key: len(value) for key, value in populations.items()},
              "status": "reviewed_functional_metrics" if rows else "no_review_labels",
              "mechanism_score": None, "retention_horizon": None}
    return result
