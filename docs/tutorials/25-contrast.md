# 25. Improve contrast without changing the picture size

**Goal** — choose between a fixed stretch and a histogram-based correction. Use the default features.

These four gray pixels occupy a narrow range, so they look almost alike. A stretch assigns the darkest sample to black and the brightest to white. Equalization gives each gray level a position based on how many samples are at or below it.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::imgproc::intensity::{Transform, entropy, equalize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let photo = Image::from_vec(4, 1, PixelFormat::Gray8, vec![80, 90, 90, 100])?;
    let stretch = Transform::Stretch { low: 80, high: 100 }.apply(photo.view())?;
    let balanced = equalize(photo.view())?;
    println!("stretch {:?}, equalized {:?}", stretch.as_bytes(), balanced.as_bytes());
    assert_eq!(stretch.as_bytes(), [0, 128, 128, 255]);
    assert_eq!(balanced.as_bytes(), [0, 170, 170, 255]);
    assert_eq!(entropy(balanced.view())?, 1.5);
    Ok(())
}
```

**Check your result.** The stretch maps 90 to the midpoint. Equalization first subtracts the count at 80. Two of the three remaining samples are at 90, so the result is two thirds of 255. Both operations preserve the three distinct intensities and their frequencies here.

**Try it.** Change one 90 to 100. Predict which mapping changes and update the assertions. For uneven lighting try `clahe(photo.view(), [2, 1], 2.)` from the same module. It blends two local mappings. On a photograph, choose tiles large enough to contain many examples of each gray level.
