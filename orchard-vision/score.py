"""Evaluate the immutable OrchardVision predictions."""
import json
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
import pyarrow.parquet as pq
from orchard import TASKS, bloom


def classify(pred, truth):
    # All four public class identifiers, including any with no predictions.
    assert set(pred) <= set(range(4))
    assert set(truth) == set(range(4))
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    hit, actual, assigned = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    print("actual rows, predicted columns:", cm.tolist())
    return {
        "f1": round(float(np.mean(2*hit/(actual+assigned))), 6),
        "precision": round(float(np.mean(hit/np.maximum(assigned, 1))), 6),
        "recall": round(float(np.mean(hit/actual)), 6),
        "skipped_samples": 0,
    }


def detect(pred, truth):
    # All objects in this dataset have the same class.
    tp, n_pred, n_gt = 0, 0, 0
    for guesses, row in zip(pred, truth, strict=True):
        assert all(label == 0 for label in row["categories"])
        gt = np.array(row["bbox"], float).reshape(-1, 4)
        assert len(gt) == len(row["categories"])
        # Ground truth is in absolute COCO xywh; predictions are xyxy.
        gt[:, 2:] += gt[:, :2]
        assert gt.max(initial=0) <= 512.001
        areas = np.prod(gt[:, 2:] - gt[:, :2], axis=1)
        used = np.zeros(len(gt), bool)
        n_pred += len(guesses)
        n_gt += len(gt)
        for box in guesses:
            if not len(gt):
                continue
            a = np.maximum(gt[:, :2], box[:2])
            b = np.minimum(gt[:, 2:], box[2:])
            inter = np.prod(np.maximum(b-a, 0), axis=1)
            area = (box[2]-box[0]) * (box[3]-box[1])
            iou = inter/(areas + area - inter)
            iou[used] = 0
            j = np.argmax(iou)
            if iou[j] >= 0.5:
                used[j] = True
                tp += 1
    assert n_gt == 10902
    return {
        "precision_at_iou50": round(tp/n_pred, 6),
        "recall_at_iou50": round(tp/n_gt, 6),
        "f1_at_iou50": round(2*tp/(n_pred+n_gt), 6),
        "true_positives": tp,
        "false_positives": n_pred-tp,
        "false_negatives": n_gt-tp,
    }


def evaluate(source, output):
    for name, (fn, count) in TASKS.items():
        print(name)
        info = json.loads((output/(name+".meta")).read_bytes())
        source_path = source / (name + ".parquet")
        payload = (output / (name + ".pred")).read_bytes()
        assert info["predictions_sha256"] == sha256(payload).hexdigest()
        assert info["input_sha256"] == sha256(source_path.read_bytes()).hexdigest()
        pred = json.loads(payload)
        key = "objects" if fn is bloom else "label"
        truth = pq.read_table(source_path, columns=[key], use_threads=False)[key].to_pylist()
        assert len(pred) == count == len(truth)
        metrics = (detect if fn is bloom else classify)(pred, truth)
        print(metrics)
        (output / (name + ".metrics")).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
