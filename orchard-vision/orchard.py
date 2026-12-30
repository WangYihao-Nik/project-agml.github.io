"""OrchardVision 1.0. CPU-only. See score.py for separate evaluation."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import cv2 as cv
import numpy as np
import pyarrow.parquet as pq


def sapota(bgr):
    """Infer size from projected area. Discoloration takes priority."""
    h, s, v = cv.split(cv.cvtColor(bgr, cv.COLOR_BGR2HSV))
    raw = ((h <= 36) & (s >= 43) & (v >= 28)).astype(np.uint8)
    contours, _ = cv.findContours(raw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 3
    mask = np.zeros_like(raw)
    cv.drawContours(mask, [max(contours, key=cv.contourArea)], -1, 1, -1)
    fruit = mask != 0
    intensity = v[fruit]
    if (intensity < 85).mean() >= 0.28 or np.median(s[fruit]) < 61:
        return 3
    area = fruit.mean()
    return 0 if area > 0.051 else (1 if area >= 0.032 else 2)


def banana(bgr):
    """Separate dark skins, green, intermediate and yellow hues."""
    h, s, v = cv.split(cv.cvtColor(bgr, cv.COLOR_BGR2HSV))
    colored = (h <= 66) & (s >= 62) & (v > 35)
    candidates = colored | (v < 74)
    regions, _ = cv.findContours(candidates.astype(np.uint8),
                                 cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not regions:
        return 1
    mask = np.zeros_like(h)
    cv.drawContours(mask, [max(regions, key=cv.contourArea)], -1, 1, -1)
    fruit = mask != 0
    hue = h[fruit & colored]
    if hue.size < fruit.sum() * 0.16:
        return 1
    green = (hue > 30).mean()
    if green > 0.63:
        return 0
    if (v[fruit] < 80).mean() > 0.49 or np.percentile(v[fruit], 75) < 105:
        return 1
    return 3 if green > 0.11 or np.median(hue) >= 26.5 else 2


def bloom(bgr):
    """Scale-adaptive local white peaks; absolute pixel edge coordinates."""
    height, width = bgr.shape[:2]
    light = 0.70 * np.min(bgr, axis=2).astype(np.float32)
    light += 0.30 * cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    blurred = [cv.GaussianBlur(light, (0, 0), x) for x in (2.1, 3.0, 4.3, 6.1, 8.6, 12.2, 17.2)]
    differences = np.stack([a - b for a, b in zip(blurred, blurred[2:])])
    response = differences.max(axis=0)
    scale = differences.argmax(axis=0)
    maxima = (response == cv.dilate(response, np.ones((9, 9), np.uint8)))
    ys, xs = np.nonzero(maxima & (response > 14) & (blurred[0] > 132))
    order = np.argsort(-response[ys, xs], kind="stable")
    # A bright disc has its strongest DoG response near a diameter of
    # four times the inner sigma. Allow a little margin for petal tips.
    selected = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        d = (11, 14, 19, 25, 33)[scale[y, x]]
        if any((x-a)**2 + (y-b)**2 < (0.32*(d+r))**2 for a, b, r in selected):
            continue
        selected.append((x, y, d))
    return [[max(x+0.5-d/2, 0), max(y+0.5-d/2, 0),
             min(x+0.5+d/2, width), min(y+0.5+d/2, height)]
            for x, y, d in selected]


TASKS = {
    "sapota_fruit_size_classification": (sapota, 6010),
    "BananaImageBD_ripeness_classification": (banana, 820),
    "almond_bloom_2023": (bloom, 100),
}


def predict(source, output):
    cv.setNumThreads(1)
    output.mkdir(exist_ok=True)
    for name, (fn, count) in TASKS.items():
        source_path = source / (name + ".parquet")
        images = pq.read_table(source_path, columns=["image"], use_threads=False)["image"]
        assert len(images) == count
        guesses = []
        start = perf_counter()
        for image in images:
            buf = np.frombuffer(image["bytes"].as_py(), np.uint8)
            bgr = cv.imdecode(buf, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            guesses.append(fn(bgr))
        seconds = perf_counter() - start
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(guesses, separators=(",", ":")).encode()
        with (output / (name + ".pred")).open("xb") as dst:
            dst.write(payload)
        manifest = {
            "dataset": name, "timestamp": now, "seconds": seconds,
            "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_sha256": sha256(source_path.read_bytes()).hexdigest(),
            "predictions_sha256": sha256(payload).hexdigest()
        }
        with (output / (name + ".meta")).open("x") as dst:
            json.dump(manifest, dst, indent=2)
        print(manifest, flush=True)


if __name__ == "__main__":
    predict(*map(Path, sys.argv[1:]))
