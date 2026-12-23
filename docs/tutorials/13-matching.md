# 13. Measure a feature match

**Goal** — recover the direction of a known shift, then check whether two different descriptors agree. Run `cargo add plimzi --path ../plimzi --features features` in the lab.

The two views borrow a single textured image. The second crop starts eight columns to the right, so a stationary feature appears eight pixels to the left. A good match should have that displacement even when its descriptor distance is nonzero.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::features::{orb, sift, nearest, nearest_sift};
use plimzi::imgproc::gaussian_blur;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut image = Image::zeros(200, 160, PixelFormat::Gray8)?;
    let mut seed = 123456789u32;
    for v in image.as_bytes_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v = seed as u8;
    }
    let image = gaussian_blur(image.view(), 1.15)?;
    let a = image.view().crop(0, 0, 192, 160)?;
    let b = image.view().crop(8, 0, 192, 160)?;
    let close = |p: [f64; 2], q: [f64; 2]| {
        (q[0] - p[0] + 8.).hypot(q[1] - p[1]) <= 1.
    };

    let left = orb(a, 8, 3, 300)?;
    let right = orb(b, 8, 3, 300)?;
    let train: Vec<_> = right.iter().map(|p| p.descriptor).collect();
    let orb_hits = left.iter().filter(|p| {
        nearest(&p.descriptor, &train).is_some_and(|(i, _)| close(p.position, right[i].position))
    }).count();

    let left = sift(a, 0.006, 3, 300)?;
    let right = sift(b, 0.006, 3, 300)?;
    let train: Vec<_> = right.iter().map(|p| p.descriptor).collect();
    let sift_hits = left.iter().filter(|p| {
        nearest_sift(&p.descriptor, &train).is_some_and(|(i, _)| close(p.position, right[i].position))
    }).count();
    println!("ORB {orb_hits}, SIFT {sift_hits}");
    assert!(orb_hits > 250 && sift_hits > 45);
    Ok(())
}
```

**Check your result.** On the reference Linux host the counts were 284 and 63. ORB uses Hamming distance over 256 bits. SIFT uses Euclidean distance over 128 floating-point bins. Compare the fraction of correct matches for each detector because each can return a different number of features. Run `cargo bench --features features,geometry,formats --bench vision` in the checkout to see counts and timing.

**Try it.** Change the crop offset to four and update the expected shift in `close`. Compare the effect of increasing the FAST threshold from 8 to 20. When the motion is unknown, pass several tentative matches to `geometry::robust_homography` to test whether they agree on one map.
