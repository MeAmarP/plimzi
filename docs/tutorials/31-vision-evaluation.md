# 31. Detect, track and evaluate YOLOv8 masks

## First run on a local photo

Use a Python environment with NumPy and ONNX Runtime on CPU. Install OpenCV
for the evaluation script. The Rust examples reuse one Python worker per run.
Only load trusted models. Review the data and model licenses before use.

```sh
python3 -m venv /tmp/plimzi-vision
export PLIMZI_PYTHON=/tmp/plimzi-vision/bin/python
"$PLIMZI_PYTHON" -m pip install numpy onnxruntime opencv-python-headless
curl -fL https://huggingface.co/mobilint/YOLOv8n/resolve/d39c9254ebe3d8fc057e6f07e09f2b34ac5ce37d/yolov8n.onnx -o det.onnx
curl -fL https://huggingface.co/mobilint/YOLOv8n-seg/resolve/c0a57c1c4851048fe39a0b0d6523e58c3b435953/yolov8n-seg.onnx -o seg.onnx
cargo run --release --features formats,objdetect --example detect_yolo -- --runtime onnx v8 640 det.onnx photo.jpg
cargo run --release --features formats,objdetect --example segment_yolo -- seg.onnx masks photo.jpg
```

Replace photo.jpg with your image path. Use a fresh output directory.
Open masks/0-0.pgm to see the highest confidence instance in white if one
was detected. Read masks/0.pgm as integers. Zero means background and 1
means person. Each pixel holds the highest scoring covering instance's
one-based COCO class ID. This map can look nearly black in a viewer.
The CSV uses zero-based image and instance indices.

## Keep IDs on a sequence

```sh
cargo run --release --features formats,objdetect --example detect_yolo -- --recover --runtime onnx v8 640 det.onnx frames/*.png
```

Use zero-padded file names in chronological order at a fixed resolution.
The first association pass uses scores of 0.25 or higher. The second
can link an unmatched track to a same-class box scoring at least 0.10
with a recovery IoU threshold of 0.20. Weak detections cannot start tracks.
This can bridge brief confidence drops. Check ID switches on your sequences,
especially after long gaps or when similar objects cross.

## Understand the inputs

Use `channels:3` in place of `v8` for three classes with decoded
`[1,7,N]` center x, center y, width, height and class probabilities.
Coordinates are in input pixels. The segmentation example expects
`[1,116,N]` including 32 mask coefficients and a second output
`[1,32,160,160]` of prototype planes. It budgets 128 MiB for retained
instance rasters per frame. Both examples use external inference.
The smaller native ONNX loader supports only a subset of opset 13 graphs.

The segmentation example rounds RGB16 and straight RGBA16 to RGB8 before
letterboxing. For a float model that can take the original precision,
write planar RGB directly. Stride counts samples. Alpha is ignored.

```rust
use plimzi::imgproc::color16::Color16;
let rgb = Color16::new(&[65535, 0, 1, 0, 65535, 0], 2, 1, 3, 6)?;
let mut chw = [0.0; 6];
rgb.normalize_into(&mut chw)?;
assert_eq!(chw, [1., 0., 0., 1., 1./65535., 0.]);
assert_eq!(rgb.to_gray16()?.len(), 2);
# Ok::<(), plimzi::core::ImageError>(())
```

## Reproduce the small annotated check

```sh
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip -o coco8-seg.zip
unzip coco8-seg.zip
"$PLIMZI_PYTHON" reference/check_segmentation.py coco8-seg det.onnx seg.onnx
```

On four validation images with 17 polygons, the script matched each
prediction in descending score order to the best unused same-class
annotation at IoU ≥ 0.5. Both examples use confidence 0.25 and NMS IoU 0.45.
Detection uses original JPEGs and polygon bounding boxes. Segmentation
uses lossless PNGs made from the decoded JPEG pixels.

| Output | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n boxes | 11 | 4 | 6 | 73.3% | 64.7% |
| YOLOv8n-seg masks | 6 | 6 | 11 | 50.0% | 35.3% |

OpenCV fills rounded polygon vertices, with smaller labels painted last
for the semantic reference. Foreground micro IoU was 43.6% after pooling
intersections and unions. Mean IoU was 26.1% across foreground classes
with nonempty union. Every instance and class raster matched between
RGB8 and RGB16 expanded by multiplying samples by 257. This checks file
conversion. Native 16-bit sensor scenes still need separate evaluation.
These four images provide a smoke test. They cannot establish general
accuracy, COCO mAP or independence from training data.
