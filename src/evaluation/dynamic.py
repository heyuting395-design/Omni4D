"""Dynamic Recall from the native IoU evaluator's exact masks and void band."""
import numpy as np


def recall_from_packed(reading):
    masks = reading["arrays"]["dynamic"]
    width = int(masks["shape"][2])
    decoded = {key: np.unpackbits(masks[key], axis=-1)[..., :width].astype(bool)
               for key in ("gt", "pred", "band")}
    truth = decoded["gt"] & ~decoded["band"]
    prediction = decoded["pred"] & ~decoded["band"]
    positives = truth.sum(axis=(1, 2))
    valid = positives > 0
    if not valid.any():
        return {"dynamic_recall": "uncomputable", "dynamic_recall_frames": 0}
    intersection = (truth & prediction).sum(axis=(1, 2))
    return {"dynamic_recall": float((intersection[valid] / positives[valid]).mean()),
            "dynamic_recall_frames": int(valid.sum())}


def evaluate(annotation, world, reference_world=None):
    from scorer.metrics.dynamic import Annotation, annotated_dynamic_iou, dynamic_iou
    from scorer.world import World
    if annotation:
        reading = annotated_dynamic_iou(Annotation(annotation), World(world))
    elif reference_world:
        reading = dynamic_iou(World(reference_world), World(world))
    else:
        return {"dynamic_recall": "uncomputable"}
    return {"dynamic_iou": reading["dynamic_iou"], **recall_from_packed(reading)}
