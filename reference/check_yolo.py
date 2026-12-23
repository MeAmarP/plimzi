"""Compare native YOLOv2–4 tiny detections with OpenCV 4.x on local RGB PNGs."""
import argparse
import csv
import io
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np


def resize(image, w, h):
    # Match Plimzi's half-pixel centers and single rounding. OpenCV's
    # integer resize can move marginal scores across the threshold.
    def axis(n, size):
        p = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1)
        i = p.astype(int)
        return i, np.minimum(i + 1, n - 1), (p - i)[:, None]

    x, u, dx = axis(image.shape[1], w)
    y, v, dy = axis(image.shape[0], h)
    lines = image[:, x] * (1 - dx) + image[:, u] * dx
    pixels = lines[y] * (1 - dy[:, None]) + lines[v] * dy[:, None]
    return np.floor(pixels + 0.5).astype(np.uint8)


def region(net):
    # Use the pre-Region output. OpenCV's Region layer can apply internal
    # class-wise suppression before our clipping and thresholding steps.
    raw = net.forward("permute_15").reshape(13, 13, 5, 85)
    rows = np.empty_like(raw)
    y, x = np.indices((13, 13))
    rows[..., :2] = (1 / (1 + np.exp(-raw[..., :2])) +
                     np.stack([x, y], axis=-1)[:, :, None, :]) / 13
    anchors = [[0.57273, 0.677385], [1.87446, 2.06253], [3.33843, 5.47434],
               [7.88282, 3.52778], [9.77052, 9.16828]]
    rows[..., 2:4] = np.exp(raw[..., 2:4]) * anchors / 13
    rows[..., 4] = 1 / (1 + np.exp(-raw[..., 4]))
    logits = raw[..., 5:]
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    rows[..., 5:] = rows[..., 4:5] * probs / probs.sum(axis=-1, keepdims=True)
    return rows.reshape(-1, 85)


def reference(net, path, version):
    image = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    h, w = image.shape[:2]
    scale = 416 / max(w, h)
    tw, th = [max(1, int(n * scale + 0.5)) for n in (w, h)]
    left, top = (416 - tw) // 2, (416 - th) // 2
    canvas = np.full((416, 416, 3), 128, np.uint8)
    canvas[top:top + th, left:left + tw] = resize(image, tw, th)
    net.setInput(cv.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    rows = region(net) if version == 2 else np.vstack(net.forward(net.getUnconnectedOutLayersNames()))
    boxes, scores, classes = [], [], []
    for row in rows[rows[:, 5:].max(axis=1) >= 0.25]:
        x, y, bw, bh = row[:4] * 416
        x0, x1 = np.clip((x - left + np.array([-bw, bw]) / 2) * w / tw, 0, w)
        y0, y1 = np.clip((y - top + np.array([-bh, bh]) / 2) * h / th, 0, h)
        if x1 <= x0 or y1 <= y0:
            continue
        boxes.append([x0, y0, x1 - x0, y1 - y0])
        classes.append(int(row[5:].argmax()) + 1)
        # OpenCV Region outputs already include objectness.
        scores.append(float(row[5:].max()))
    if not boxes:
        return []
    keep = cv.dnn.NMSBoxesBatched(boxes, scores, classes, 0., 0.45)
    result = []
    for i in keep:
        x, y, bw, bh = boxes[i]
        result.append([classes[i], scores[i], x, y, x + bw, y + bh])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--version", choices=[2, 3, 4], type=int, default=3)
    args = parser.parse_args()
    base = args.directory / f"yolov{args.version}-tiny"
    weights = base.with_suffix(".weights")
    cfg = base.with_suffix(".cfg")
    net = cv.dnn.readNetFromDarknet(str(cfg), str(weights))
    output = subprocess.check_output([
        "cargo", "run", "--locked", "--release", "--quiet", "--features",
        "objdetect,formats", "--example", "detect_yolo", "--", weights, *args.images
    ], text=True)
    actual = [[] for _ in args.images]
    for row in csv.reader(io.StringIO(output.split("\n", 1)[1])):
        actual[int(row[0])].append(list(map(float, row[1:7])))
    for path, found in zip(args.images, actual):
        expected = reference(net, path, args.version)
        if len(found) != len(expected):
            raise ValueError(f"{path}: {len(found)} boxes vs {len(expected)}")
        if found:
            delta = np.abs(np.array(found) - np.array(expected))
            print(path, len(found), "boxes, max score and edge errors",
                  delta[:, 1].max(), delta[:, 2:].max())
            if not np.all(delta <= [0, 0.001, 0.1, 0.1, 0.1, 0.1]):
                raise ValueError(f"{path}: class, score or coordinate mismatch")
        else:
            print(path, "no boxes")
    if not any(actual):
        raise ValueError("include at least one positive example")


if __name__ == "__main__":
    main()
