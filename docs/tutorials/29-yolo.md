# 29. Detect and track objects with YOLOv3-tiny

**Goal** — run a pretrained detector on local images, inspect its boxes and link observations across a sequence. Use the checkout root for shell commands.

## Detect objects in a photograph

Supply the standard 80-class COCO YOLOv3-tiny Darknet weights. The native Rust detector uses a fixed 416 × 416 network. It needs no Python installation, OpenCV or camera. The repository does not distribute weights. Set the directory to your local copy.

```sh
models=/path/to/models/yolov3
cargo run --locked --release --features formats,objdetect --example detect_yolo -- \
  "$models/yolov3-tiny.weights" photo.png
```

The verified file is 35,434,956 bytes, with SHA-256
`dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c`.
Use trusted weights. The loader checks the header and layout. The file does not describe its class meanings. Other YOLO variants, custom configurations and ONNX graphs need separate loaders.

The output has one CSV row per surviving detection. The first input image is 0. Class IDs start at 1, with 1 for person and 3 for car. The name column gives the display label. Coordinates are pixels in the original decoded image. Subtract left from right to find the width. Right and bottom are exclusive. A frame without detections produces no rows.

The model combines objectness and the best class probability. The example discards scores below 0.25. It then suppresses lower-scoring boxes of the same class whose intersection over union exceeds 0.45. Change the arguments to `detect` in `examples/detect_yolo.rs` to experiment. A score is a model prediction. Evaluating accuracy requires labeled images.

## Follow an object through a video

Use FFmpeg to sample five equally spaced RGB frames from a trusted local file. A fresh directory keeps earlier frames out of this run.

```sh
frames=$(mktemp -d)
ffmpeg -v error -ss 1 -i clip.mp4 -vf 'fps=5,scale=640:-2' -frames:v 5 "$frames/%03d.png"
cargo run --locked --release --features formats,objdetect --example detect_yolo -- \
  --track "$models/yolov3-tiny.weights" "$frames"/*.png > "$frames/tracks.csv"
cat "$frames/tracks.csv"
```

The example loads weights once. Tracking requires equal image sizes and chronological arguments. The tracker predicts motion using constant velocity and associates same-class boxes at a minimum IoU of 0.25. It allows two missed frames and up to 256 observations per frame. Check whether a track keeps its ID as its coordinates change. IDs can change after occlusion or rapid motion.

## Decode output from another inference engine

Enable `objdetect` in the lab. This example needs no model. A 4 × 2 image is scaled to 8 × 4 and padded by two rows above and below. We supply two overlapping detections in the padded coordinate system.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::objdetect::yolo::{Input, Layout};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = Image::zeros(4, 2, PixelFormat::Rgb8)?;
    let input = Input::new(image.view(), [8, 8], 128)?;
    assert_eq!(input.samples().len(), 3 * 8 * 8);
    let rows = [
        4., 4., 4., 4., 0.9, 0.2, 0.8,
        4., 4., 4., 4., 0.6, 0.1, 0.9,
    ];
    let boxes = input.decode(&rows, 2, Layout::RowsWithObjectness, 0.25, 0.45)?;
    assert_eq!(boxes.len(), 1);
    assert_eq!(boxes[0].class, 2);
    assert_eq!(boxes[0].bounds, [1., 0., 3., 2.]);
    assert!((boxes[0].score - 0.72).abs() < 1e-6);
    Ok(())
}
```

Use `Input::samples()` as normalized planar RGB input. The decoder expects box centers and sizes in network pixels and probabilities. Use `RowsWithObjectness` for packed rows of shape `[N, 5 + classes]` or `Channels` for `[4 + classes, N]` without objectness. Raw logits and anchor offsets must be decoded first. At most 4,096 boxes may survive filtering before suppression.

## Check against OpenCV

For the optional reference comparison, install NumPy and OpenCV Python 4.14 in an isolated environment. Place the matching `yolov3-tiny.cfg` beside the weights. Use RGB PNG files with at least one positive detection.

```sh
python3 reference/check_yolo.py "$models" "$frames"/*.png
```

The script matches the resize convention and checks class IDs and counts exactly. It allows absolute differences of 0.001 in score and 0.1 pixel per edge. For a weights-free check, run `cargo test --locked -p plimzi-objdetect yolo`.
