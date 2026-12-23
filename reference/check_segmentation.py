"""Evaluate COCO8-seg validation images with local YOLOv8 ONNX exports."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def run(example, *args):
    result = subprocess.run(
        ["cargo", "run", "-q", "--release", "--locked", "--features",
         "formats,objdetect", "--example", example, "--", *args],
        check=True, text=True, stdout=subprocess.PIPE,
        env=dict(os.environ, PLIMZI_PYTHON=sys.executable),
    )
    return list(csv.DictReader(result.stdout.splitlines()))


def read(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(path)
    return image


def labels(path, h, w):
    for line in path.read_text().splitlines():
        category, *values = line.split()
        points = np.array(values, float).reshape(-1, 2) * [w, h]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
        yield int(category) + 1, mask.astype(bool), (*points.min(0), *points.max(0))


def box_iou(a, b):
    def area(box):
        x, y, r, d = box
        return max(0, r-x) * max(0, d-y)
    overlap = area((max(a[0], b[0]), max(a[1], b[1]),
                    min(a[2], b[2]), min(a[3], b[3])))
    return overlap / (area(a) + area(b) - overlap)


def mask_iou(a, b):
    return (a & b).sum() / (a | b).sum()


def matches(rows, truth, iou):
    remaining = list(truth)
    for category, pred in rows:
        best, index = max(((iou(pred, item), j)
                           for j, (c, item) in enumerate(remaining)
                           if c == category), default=(0, -1))
        if best >= 0.5:
            remaining.pop(index)
    tp = len(truth) - len(remaining)
    return np.array([tp, len(rows) - tp, len(remaining)])


def predictions(rows, index):
    return sorted((r for r in rows if int(r["image"]) == index),
                  key=lambda r: -float(r["score"]))


def evaluate(root, detector, segmenter, tmp):
    paths = sorted((root / "images/val").glob("*.jpg"))
    if not paths:
        raise ValueError("expected COCO8-seg images/val/*.jpg")
    inputs = []
    for i, path in enumerate(paths):
        image = read(path)
        for depth, frame in [(8, image), (16, image.astype(np.uint16) * 257)]:
            inputs.append(tmp / f"{i}-{depth}.png")
            if not cv2.imwrite(str(inputs[-1]), frame):
                raise OSError(inputs[-1])
    out = tmp / "masks"
    boxes = run("detect_yolo", "--runtime", "onnx", "v8", "640", detector, *paths)
    masks = run("segment_yolo", segmenter, out, *inputs)
    confusion = np.zeros((81, 81), dtype=np.int64)
    totals = np.zeros((2, 3), dtype=np.int64)
    for i, path in enumerate(paths):
        k = 2 * i
        pred = read(out / f"{k}.pgm")
        np.testing.assert_array_equal(pred, read(out / f"{k+1}.pgm"))
        h, w = read(path).shape[:2]
        truth = list(labels(root / "labels/val" / path.with_suffix(".txt").name, h, w))
        semantic = np.zeros((h, w), dtype=np.int32)
        for c, mask, _ in sorted(truth, key=lambda t: -int(t[1].sum())):
            semantic[mask] = c
        np.add.at(confusion, (semantic, pred), 1)
        detected = [(int(r["class"]), tuple(float(r[key]) for key in
                     ("left", "top", "right", "bottom"))) for r in predictions(boxes, i)]
        totals[0] += matches(detected, [(c, b) for c, _, b in truth], box_iou)
        rows = predictions(masks, k)
        other = predictions(masks, k+1)
        if len(rows) != len(other):
            raise ValueError(f"instance count differs for {path}")
        instances = []
        for a, b in zip(rows, other):
            if a["class"] != b["class"]:
                raise ValueError(f"class differs for {path}")
            mask = read(out / f"{k}-{a['instance']}.pgm")
            np.testing.assert_array_equal(mask, read(out / f"{k+1}-{b['instance']}.pgm"))
            instances.append((int(a["class"]), mask != 0))
        totals[1] += matches(instances, [(c, m) for c, m, _ in truth], mask_iou)
    tp = confusion.diagonal()[1:]
    union = (confusion.sum(0) + confusion.sum(1))[1:] - tp
    active = union > 0
    print(len(paths), "images with identical RGB8 and expanded RGB16 mask rasters")
    print("foreground micro IoU", tp.sum()/union.sum(),
          "mean IoU", (tp[active]/union[active]).mean())
    for name, (ok, fp, fn) in zip(["boxes", "instances"], totals):
        print(name, "TP FP FN", ok, fp, fn, "precision", ok/max(1, ok+fp),
              "recall", ok/max(1, ok+fn))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("expected COCO8_SEG_DIR DETECTOR.onnx SEGMENTER.onnx")
    with tempfile.TemporaryDirectory() as directory:
        evaluate(Path(sys.argv[1]), *sys.argv[2:], Path(directory))
