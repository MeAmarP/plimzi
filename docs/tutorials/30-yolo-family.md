# 30. Choose and run a YOLO detector through v7

Start with [lesson 29](29-yolo.md) for CSV columns and tracking. This lesson uses local files. No command needs a camera. The model's training framework, the saved graph and the detector's output format are separate choices. Check the actual tensor shapes before selecting a profile.

## Choose a route

| Model | File and inference path | Output contract and evidence |
| --- | --- | --- |
| YOLOv1 | Compatible ONNX or PyTorch export | `voc` consumes one 1,470-value VOC grid. Tested with generated predictions only. |
| YOLOv2, v3, v4 tiny | Original COCO Darknet weights, native Rust | 416 × 416, fixed graphs and anchors. Tested with pretrained weights. |
| Full YOLOv2, v3, v4 | Darknet weights and matching cfg through OpenCV 4.14 | `coco` for 80 classes. Pretrained smoke tests. OpenCV may filter predictions inside the graph. |
| YOLOv5 | ONNX or PyTorch export | `coco` for decoded rows or `maps` for the specific three-map export below. Tested pretrained ONNX examples of both. |
| YOLOv6, v7 | ONNX or PyTorch export | `coco` for decoded rows. Tested with pretrained YOLOv6n and YOLOv7 ONNX exports. |

The native path requires only the Rust features shown below. The external route starts one local Python process and reuses it for every image. Plimzi prepares the RGB input, maps coordinates back to the source, filters scores and applies class-wise suppression. All routes share the same optional tracker.

## Run the native tiny models

From the checkout root set `models` to the parent of your model directories. Use the bundled cat photo or substitute your own image path. Weights stay outside the repository.

```sh
models=/path/to/models
for v in 2 3 4; do
  cargo run --release --locked --features formats,objdetect --example detect_yolo -- \
    "$models/yolov$v/yolov$v-tiny.weights" docs/images/chelsea.png
done
```

`Tiny::from_darknet` distinguishes the supported files by length and checks their headers. The expected sizes in bytes are 44,948,600 for v2, 35,434,956 for v3 and 24,251,276 for v4. The original `TinyV3` API remains available. The v2 head uses five anchors and class softmax. The v4 graph splits channels, rejoins feature maps and scales the predicted center offsets. Swapping weight files between these architectures gives invalid results.

## Run an exported model

Use a trusted local Python environment with NumPy and the chosen CPU backend. Only load trusted model files. Python isolated mode controls imports, but does not sandbox model execution. Worker memory use and execution time depend on the runtime and model. The worker is unavailable on WebAssembly.

```sh
python3 -m venv ../plimzi-yolo-env
export PLIMZI_PYTHON="$PWD/../plimzi-yolo-env/bin/python"
"$PLIMZI_PYTHON" -m pip install numpy onnxruntime
cargo run --release --locked --features formats,objdetect --example detect_yolo -- \
  --runtime onnx coco 640 yolov7.onnx docs/images/chelsea.png
```

Replace `onnx coco 640 yolov7.onnx` with one of the following argument sequences. Install the indicated package in the same environment. Model files are caller supplied.

| Arguments | Python package | Use |
| --- | --- | --- |
| `onnx coco 640 yolov5s.onnx` | onnxruntime | Decoded COCO boxes |
| `onnx maps 640 yolov5s.onnx` | onnxruntime | Raw NHWC feature maps |
| `onnx coco 640 yolov6n.onnx` | onnxruntime | Rows with an objectness column, which may be constant one |
| `torch coco 640 detector.pt2` | torch | CPU inference program saved by `torch.export.save` |
| `torchscript 3 640 detector.torchscript` | torch with `torch.jit.load` | Three custom classes, blank CSV name column |
| `darknet coco 608 yolov4.weights` | opencv-python-headless 4.14 | Requires `yolov4.cfg` alongside the weights |
| `onnx voc 448 detector.onnx` | onnxruntime | Compatible 20-class YOLOv1 grid |

For tracking, insert `--track` before `--runtime` and pass equally spaced images in time order. The CSV uses one-based class IDs. Use a numeric class count in place of `coco` for custom labels. The example accepts square inputs. The Rust API accepts a width and height up to 2048 each.

### If you train with PyTorch

Export an evaluation-mode CPU model that takes one batch of RGB floats scaled to 0–1. Include the head's coordinate decoding before export for the rows profile. Use a matching PyTorch version for export and deployment. A training checkpoint, state dictionary or arbitrary .pt file is insufficient. The adapter never calls `torch.load`. For a model whose forward method already returns the required rows, export from your training project as follows.

```python
import torch

model = model.cpu().eval()  # Your initialized model with weights loaded
sample = torch.zeros(1, 3, 640, 640)
with torch.no_grad():
    rows = model(sample)
    assert rows.ndim == 3 and rows.shape[0] == 1 and rows.shape[2] == 85
    program = torch.export.export(model, (sample,))
    torch.export.save(program, "detector.pt2")
```

If forward returns auxiliary maps, wrap the model so its first output is the decoded tensor. Test the saved graph on known inputs. The generated PyTorch checks use a small synthetic module. Compatibility of an individual pretrained PyTorch graph depends on its operators and output contract.

## Inspect the output contract

All profiles use batch one, float32 and centered letterboxing. The example pads with gray 114 for exported models and 128 for Darknet. The worker limits output to 16,777,216 values. At most 4,096 candidates may survive score and geometry filtering before suppression.

- **coco or numeric class count** uses NCHW input and one output of shape `[1, N, 5 + classes]`. Each row contains center x and y, width and height in model pixels, objectness, and class probabilities. Scores are objectness times the largest class probability. ONNX exports with integrated NMS, normalized boxes, missing objectness, auxiliary outputs or transposed rows require a different adapter.
- **maps** uses NHWC input and exactly three NHWC YOLOv5 COCO logit maps. Strides are 8, 16 and 32 in that order. Each cell has 255 values in three anchor groups. Both input dimensions must be multiples of 32. See the fixed anchors in [export.rs](../../crates/plimzi-objdetect/src/yolo/export.rs).
- **voc** uses NCHW and `[1, 1470]` in Darknet order. The first 980 values are 20 class probabilities per cell, followed by 98 confidences and 98 groups of four box values. Center offsets use cell units and square-root sizes use image units. This differs from an interleaved 7 × 7 × 30 output. Supply probabilities in the unit interval.

Try a box without a model. In the lab enable `objdetect`. This checks the model-to-image coordinate conversion and the score multiplication.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::objdetect::yolo::{Export, Input};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frame = Image::zeros(80, 40, PixelFormat::Rgb8)?;
    let input = Input::new(frame.view(), [160, 160], 114)?;
    let row = [80., 80., 40., 20., 0.8, 0.25, 0.75];
    let boxes = input.decode_export(&row, Export::Rows { classes: 2 }, 0.5, 0.45)?;
    assert_eq!(boxes[0].class, 2);
    assert_eq!(boxes[0].bounds, [30., 15., 50., 25.]);
    assert!((boxes[0].score - 0.6).abs() < 1e-6);
    Ok(())
}
```

## Reproduce verification

Run `cargo test --locked -p plimzi-objdetect yolo` for generated Rust checks. With NumPy, OpenCV 4.14 and the corresponding local cfg and weights, run `python3 reference/check_yolo.py --version 4 "$models/yolov4" docs/images/chelsea.png`. Repeat for 2 and 3. For v2 the script decodes OpenCV's pre-Region tensor independently so both implementations filter at the same stage.

Run `"$PLIMZI_PYTHON" reference/check_yolo_runtime.py` with NumPy, torch, onnx and onnxruntime installed. It checks two images per session, a generated VOC vector and rejection of incompatible outputs. The TorchScript part runs when tracing and loading are available.

The local ONNX smoke tests used [YOLOv5s rows](https://huggingface.co/mobilint/YOLOv5s/tree/ff7d8e02d6e64400293304964d3f6dc858910e55), [YOLOv5s maps](https://huggingface.co/amd/yolov5s/tree/581c9a2ba5a3d816888391c79b6250ee0f44d60b), [YOLOv6n](https://huggingface.co/Renesas/YOLOv6-N-ONNX/tree/e23f9e2698d8ad581cad325728303ab3ec09e86f) and [YOLOv7](https://huggingface.co/mobilint/YOLOv7/tree/e1f8d3e4956c68f284538e4ec8b8bd55e753c0cf). These checks exercise inference and decoding. They do not establish accuracy on a labeled dataset.
