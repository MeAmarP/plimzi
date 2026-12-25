"""Compare Plimzi with two local CPU detectors on the same raw predictions."""
import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import ssd300_vgg16
from torchvision.transforms.functional import to_tensor
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected weights or configuration: {path}")


def compare(name, photo, boxes, scores, expected):
    data = b"".join(t.numpy().astype("<f4").tobytes() for t in (boxes, scores))
    command = ["cargo", "run", "--quiet", "--locked", "--features", "objdetect",
               "--example", "decode_detectors", "--", name, *map(str, photo.size)]
    output = subprocess.check_output(command, input=data).decode()
    actual = np.array([line.split(",") for line in output.splitlines()], dtype=float).reshape(-1, 6)
    bounds = expected["boxes"].numpy().clip(0, [*photo.size, *photo.size])
    labels = expected["labels"].numpy() + int(name == "rtdetr")
    if not len(labels):
        raise ValueError(f"{name}: no reference detections at 0.5")
    np.testing.assert_array_equal(actual[:, 0], labels)
    np.testing.assert_allclose(actual[:, 1], expected["scores"].numpy(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual[:, 2:], bounds, atol=0.01, rtol=0)
    print(f"{name} matched {len(labels)} detections")
    print(output, end="")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    weights = args.models / "ssd.pth"
    folder = args.models / "rtdetr"
    verify(weights, "b556d3b43ab6c3f63d81bfb8835fe8756ac22da664357da100dccf96b6a6b42d")
    verify(folder / "config.json", "2ed2a305c51eef46715eb755a02b2a266ecfb752936cc9574bb5714601c2742d")
    verify(folder / "model.safetensors", "5263d5521eff3e356f6cd8a371fd5dfb891725beda5f713674f79669115cdc64")
    torch.set_num_threads(4)
    ssd = ssd300_vgg16(weights=None, weights_backbone=None, score_thresh=0.5).eval()
    ssd.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    raw = {}
    ssd.head.register_forward_hook(lambda module, inputs, output: raw.update(output))
    processor = RTDetrImageProcessor()
    detr = RTDetrForObjectDetection.from_pretrained(folder, local_files_only=True,
                                                    use_safetensors=True).eval()
    for path in args.images:
        print(path)
        with Image.open(path) as image:
            photo = image.convert("RGB")
        reference = ssd([to_tensor(photo)])[0]
        compare("ssd300", photo, raw["bbox_regression"][0],
                raw["cls_logits"][0].softmax(-1), reference)
        output = detr(**processor(images=photo, return_tensors="pt"))
        reference = processor.post_process_object_detection(
            output, threshold=0.5, target_sizes=[(photo.height, photo.width)]
        )[0]
        compare("rtdetr", photo, output.pred_boxes[0], output.logits[0].sigmoid(), reference)


if __name__ == "__main__":
    main()
