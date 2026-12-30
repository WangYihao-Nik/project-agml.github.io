"""Verify the data, prediction bytes and rounded metrics of a rerun."""
from hashlib import sha256
from pathlib import Path
import json
import sys

base = Path(sys.argv[1])
for name, item in json.loads(Path("manifest.json").read_bytes()).items():
    pred = (base / (name + ".pred")).read_bytes()
    metrics = json.loads((base / (name + ".metrics")).read_bytes())
    meta = json.loads((base / (name + ".meta")).read_bytes())
    ok = (sha256(pred).hexdigest() == item["predictions_sha256"]
          and meta["input_sha256"] == item["input_sha256"]
          and metrics == item["metrics"])
    if not ok:
        raise RuntimeError("Different predictions, data or metrics for " + name)
    print(name, "OK", metrics)
