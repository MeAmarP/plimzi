# 16. Run a tiny convolutional network

In the lab run `cargo add plimzi --path ../plimzi --features dnn`.
Use the synthetic edge classifier from this checkout. No downloads or
Python runtimes are needed. The input is a grayscale image with two rows.
Each row contains four samples and one extra byte of padding.

```rust
use plimzi::{
    core::{ImageView, PixelFormat},
    dnn::{Network, blob},
};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Path::new("crates/plimzi-dnn/tests/data/edges.onnx");
    let path = if model.exists() { model.to_owned() } else { Path::new("../plimzi").join(model) };
    let net = Network::from_onnx(&std::fs::read(path)?)?;
    let bytes = [0, 1, 0, 2, 255, 1, 1, 1, 0, 255];
    let image = ImageView::from_bytes(4, 2, PixelFormat::Gray8, 5, &bytes)?;
    let input = blob(image, &[0.], 1.)?;
    assert_eq!(input.shape(), &[1, 1, 2, 4]);
    assert_eq!(input.shape(), net.input_shape());
    let scores = net.run(input.data())?;
    let feature = net.descriptor(image)?;
    assert!((feature.iter().map(|x| x*x).sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(net.output_shape(), &[1, 2]);
    assert!((scores[1] - 0.5621765).abs() < 1e-6);
    println!("{scores:?}");
    Ok(())
}
```

Read the dimensions as batch, channels, height and width. Two filters
measure neighboring differences in opposite directions. ReLU clips
negative responses, max pooling keeps local peaks and global pooling
averages those peaks. Softmax converts the pair into probabilities.
The descriptor call runs a second pass on pixels divided by 255 and
normalizes the output to unit length. Use matching preprocessing for
all patches when comparing descriptors by Euclidean distance.

Change just the two 255 padding bytes. Both scores should stay the same.
Next halve the scale in `blob` and inspect the new scores before the
assertion. Compare the original with the [Python example](../../bindings/python/README.md#run-a-trusted-model).
