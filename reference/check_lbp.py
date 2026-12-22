"""Regression checks on external OpenCV assets. Run from the checkout root."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

main = Path(sys.argv[1])
model = main / "modules/java/test/common_test/res/raw/lbpcascade_frontalface.xml"
photos = main / "samples/data"
hashes = {
    model: "529f217132809f287aaed5cd35dc00d9bc9b2afebe46dd1fe90ecb67f1daad0d",
    photos / "lena.jpg": "7de7ed51a1594fff247f4cae2301eceacf5313d6011e37b4a4c8733f7bb72c07",
    photos / "messi5.jpg": "1d570e49654e84c7a943918537bd9e5e1ef82920152e147c834006e235be97c9",
    photos / "fruits.jpg": "9c031d80a1c52da5eca790db896baffec6a7e52bf786cdb7bbfca5c7f880e6a1",
}
for path, digest in hashes.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected reference file {path}")

build = subprocess.run(
    ["cargo", "build", "--locked", "--release", "--features", "formats,objdetect",
     "--example", "detect_lbp", "--message-format=json"],
    stdout=subprocess.PIPE, text=True, check=True,
)
[binary] = [a["executable"] for a in map(json.loads, build.stdout.splitlines())
            if a.get("executable") and a["target"]["name"] == "detect_lbp"]
# Approximate top boxes from Plimzi. These compare revisions on known images,
# not recognition accuracy or equality to OpenCV's rectangle grouping.
for name, expected in [
    ("lena.jpg", [214, 202, 396, 384]),
    ("messi5.jpg", [229, 95, 262, 129]),
    ("fruits.jpg", None),
]:
    output = subprocess.check_output([binary, model, photos / name], text=True)
    rows = list(csv.DictReader(output.splitlines()))
    print(name, len(rows), "detections")
    if expected is None:
        if rows:
            raise ValueError(f"unexpected detection on {name}")
        continue
    if not rows:
        raise ValueError(f"no detection on {name}")
    bounds = [float(rows[0][k]) for k in ("left", "top", "right", "bottom")]
    if not all(abs(x - y) <= 3 for x, y in zip(bounds, expected)):
        raise ValueError(f"top box changed on {name}: {bounds}")
