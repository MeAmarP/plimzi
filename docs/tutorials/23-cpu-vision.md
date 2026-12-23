# 23. Segment motion and track regions on the CPU

A **mask** labels pixels. A **detection** puts a box around one region.
A **track** links boxes across frames. This lesson connects all three
using ordinary CPU code. The small [ONNX model](../../reference/motion_model.py)
has hand-written weights. It detects changes in brightness. A moving person
can produce several regions, and a motionless person may produce none.
Track IDs count sequences of boxes, so they cannot tell you how many people
appeared in a scene.

## Try a local video

Install FFmpeg on your PATH. From the repository root, replace the clip
path in these commands with a trusted local file. Each run writes a CSV
to the shell's standard output and a summary to standard error.

```sh
cargo run --locked --release --features dnn,objdetect,ffmpeg --example track_motion -- \
  "samples/clip.mp4" > changes.csv
cargo run --locked --release --features dnn,objdetect,ffmpeg --example track_motion -- \
  "samples/clip.mp4" --background > background.csv
```

Frame 0 initializes the reference. The first command compares adjacent
frames. The second starts with the same reference and moves it 10% toward
each new frame after inference. Try both on a fixed view with slow motion.
The running background can reveal a gradual change. Moving the entire view,
switching on a light or cutting to a new scene can trigger both methods.

Each CSV row describes one region. Frame numbers start at zero. Timestamps
follow the [decoder's reconstructed clock](20-local-media.md). The left and
top boundaries are inclusive. Right and bottom are exclusive. Coordinates
are scaled back to the decoded frame, rounding outward. A frame with no
qualifying regions produces no rows and still advances the tracker.

## Reproduce a known detection

In the lab run `cargo add plimzi --path ../plimzi --features dnn,objdetect`.
The following experiment needs no video decoder. It uses a dark background
and moves a bright rectangle four pixels to the right each frame.

```rust
use plimzi::{
    dnn::Network,
    imgproc::Connectivity,
    objdetect::{from_labels, tracking::MultiTracker},
};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Path::new("crates/plimzi-dnn/tests/data/motion.onnx");
    let path = if model.exists() { model.to_owned() } else { Path::new("../plimzi").join(model) };
    let net = Network::from_onnx(&std::fs::read(path)?)?;
    let mut tracker = MultiTracker::new(0.15, 2)?;
    let mut frames = vec![0.0; 2 * 96 * 160];
    for left in [10, 14, 18] {
        let current = &mut frames[96 * 160..];
        current.fill(0.);
        for row in current.chunks_exact_mut(160).skip(20).take(10) {
            row[left..left + 14].fill(1.);
        }
        let map = net.segment(&frames, 0.75)?;
        let boxes = from_labels(map.labels.view(), &map.scores, Connectivity::Eight, 64)?;
        assert_eq!(tracker.update(&boxes)?, [1]);
        assert_eq!(boxes[0].bounds, [(left - 1) as f32, 19., (left + 15) as f32, 31.]);
    }
    Ok(())
}
```

The input has shape `[1, 2, 96, 160]`. The first plane is the reference
and the second is the current image, both scaled to 0–1. A depthwise
convolution blurs each plane separately. Pointwise convolutions and ReLU
compute the magnitude of their difference. Channel Softmax converts two
scores per pixel into background and foreground probabilities. These
synthetic scores have no calibration against real-world objects.

The blur spreads the rectangle one pixel past each side at the 0.75
threshold. Eight-connected regions with at least 64 pixels become
detections. The tracker predicts each center at constant velocity and
matches boxes of the same class by maximizing total intersection over
union. A match needs at least 0.15 overlap. A track may miss two frames.
Use `tracker.update(&[])?` for a frame without detections.

## Experiment

Change 64 to 200. Each region contains 188 pixels, so the assertion now
fails. Restore the area and try jumping from 10 to 40. Without overlap
the tracker starts a new ID. Read the [integration test](../../tests/cpu_vision.rs)
to see how motion prediction helps after an occlusion.

For a model that already emits box coordinates, use
`objdetect::decode_boxes` with rows of center x, center y, width, height,
objectness and one probability per class. Pass coordinates in pixels.
It clips to the image, filters by the product of objectness and class
probability, and suppresses overlapping boxes within each class. It does
not decode raw anchor grids. The native loader supports only the
[documented ONNX subset](../../COVERAGE.md#models-dependencies-and-fixtures).
