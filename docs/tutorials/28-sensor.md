# 28. Track subtle changes in a 16-bit image

**Goal** — keep two neighboring gray levels distinct, measure a predicted mask and follow the same detection across frames. In the lab enable `cargo add plimzi --path ../plimzi --features dnn,objdetect`. This exercise reuses the small CPU model from [lesson 23](23-cpu-vision.md).

Both 32768 and 32769 become 128 when you discard the low byte. We know the simulated background and object levels, so we can scale those exact values to 0 and 1. A real sensor needs a calibrated range wide enough to tolerate noise. Keep that range fixed between frames.

```rust
use plimzi::{
    dnn::Network,
    imgproc::{Connectivity, contours, gray16::Gray16, overlap, shape::fourier_descriptor},
    objdetect::{from_labels, tracking::MultiTracker},
};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Path::new("crates/plimzi-dnn/tests/data/motion.onnx");
    let path = if model.exists() { model.to_owned() } else { Path::new("../plimzi").join(model) };
    let net = Network::from_onnx(&std::fs::read(path)?)?;
    let mut tracker = MultiTracker::new(0.25, 1)?;
    let mut input = vec![0.; 2 * 160 * 96];
    let mut raw = vec![32768; 160 * 96];
    Gray16::new(&raw, 160, 96, 160)?.normalize_into(&mut input[..160*96], 32768, 32769)?;
    for x in [10, 14, 18] {
        raw.fill(32768);
        for row in raw.chunks_exact_mut(160).skip(20).take(10) {
            row[x..x+14].fill(32769);
        }
        let plane = Gray16::new(&raw, 160, 96, 160)?;
        plane.normalize_into(&mut input[160*96..], 32768, 32769)?;
        let prediction = net.segment(&input, 0.75)?;
        let labels = prediction.labels.view();
        let boxes = from_labels(labels, &prediction.scores, Connectivity::Eight, 64)?;
        assert_eq!(tracker.update(&boxes)?, [1]);

        let mut truth = plane.threshold(32768)?;
        // Convert white mask values to the model's foreground class ID.
        for v in truth.as_bytes_mut() { *v = u8::from(*v != 0); }
        let counts = overlap::evaluate(labels, truth.view(), None)?[1];
        assert_eq!(counts.iou(), Some(140. / 188.));
        let paths = contours(labels)?;
        let shape = fourier_descriptor(paths.first().ok_or("no contour")?, 64)?;
        println!("x {x}, Dice {:?}, first magnitude {}", counts.dice(), shape[0]);
    }
    Ok(())
}
```

**Check your result.** All three frames keep ID 1. The model finds all 140 foreground pixels and includes 48 extra pixels around them. Intersection over union is about 0.745. The Fourier magnitudes describe the shape independently of its position. The tracker uses the boxes for association.

**Try it.** Change both calibration ranges to 0 through 65535. Inspect the scores before the first assertion. The two levels are now almost identical to this model.

For a single-channel PNG or TIFF from [lesson 12](12-precision.md), borrow the decoded samples with `Gray16::new(&image.samples, width, height, width)`. Check that `image.channels == 1` and that dimensions match the model. The stride counts 16-bit samples. The same view supports `otsu`, `equalize`, `smooth` and signed `sobel` gradients.
