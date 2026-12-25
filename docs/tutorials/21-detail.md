# 21. Smooth a noisy edge and group nearby pixels

In the lab run `cargo add plimzi --path ../plimzi --features contrib,photo`.
A guidance image tells a filter where to preserve a boundary. In this
small experiment the left block has intensity 10 and the right one 90.
The noisy observations vary by two levels. A separate guide has the same
boundary and no noise.

```rust
use plimzi::{
    contrib::{guided, regions::superpixels},
    core::{Image, PixelFormat},
    photo::psnr,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = |bytes| Image::from_vec(4, 2, PixelFormat::Gray8, bytes);
    let guide = image(vec![0, 0, 255, 255, 0, 0, 255, 255])?;
    let noisy = image(vec![8, 12, 88, 92, 12, 8, 92, 88])?;
    let target = image(vec![10, 10, 90, 90, 10, 10, 90, 90])?;
    let linear = guided::filter(guide.view(), noisy.view(), 1, 0.1)?;
    let joint = guided::joint_bilateral(guide.view(), noisy.view(), 2, 100., 1.)?;
    assert_eq!(linear, target);
    assert!(psnr(target.view(), joint.view())?.is_infinite());
    let regions = superpixels(linear.view(), 2, 10., 5)?;
    assert_eq!(regions.count, 2);
    assert_eq!(regions.labels, [0, 0, 1, 1, 0, 0, 1, 1]);
    Ok(())
}
```

The linear filter fits a local line and averages its coefficients.
The joint filter weights nearby measurements by distance and guide
similarity. Both recover the clean pixels exactly in this example.
A perfect match gives infinite peak signal-to-noise ratio (PSNR).
The final step assigns each pixel a label. Equal labels form one
four-connected region. The grid step controls the initial seed spacing.

Try replacing the guide with a uniform image. Print the filtered rows
before the assertions. Without a boundary cue the filters can mix the
two blocks. On a real photograph with no separate guide, pass the noisy
image twice. The [noise experiment](../../reference/BENCHMARKS.md#edge-preserving-denoising)
does this and reserves clean pixels for scoring.

From the checkout root, try the bundled cat photo. The guided filter should improve PSNR from about 26.6 to 29.6 dB. Use the pinned OpenCV photograph for the benchmark comparison.

```sh
cargo run --locked --features contrib,photo,formats --example verify_detail -- \
  docs/images/chelsea.png
```

For a fractional crop, see [the registration check](../../reference/motion.rs).
It refines an integer estimate of the second view's origin in the first.
The sign matters when resampling the views for comparison.
