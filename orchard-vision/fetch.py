"""Download the three pinned public parquet files into ./agml/."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json
import re


for name, item in json.loads(Path("manifest.json").read_bytes()).items():
    if not re.fullmatch("[A-Za-z0-9_]+", name):
        raise ValueError("Unexpected dataset name")
    url = item["url"]
    if not url.startswith("https://huggingface.co/datasets/Project-AgML/" + name + "/resolve/"):
        raise ValueError("Unexpected host or path")
    path = Path("agml") / (name + ".parquet")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        body = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            body = response.read(20_000_000)
    if sha256(body).hexdigest() != item["input_sha256"]:
        raise ValueError("Unexpected input hash for " + name)
    if not path.exists():
        with path.open("xb") as out:
            out.write(body)
    print(name, "OK")
