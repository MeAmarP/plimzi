# 5. Estimate a soft mask

**Goal** — use known foreground and background samples to estimate opacity along an uncertain edge.

Run `cargo add plimzi --path ../plimzi --features contrib` in the lab. A **trimap** uses exactly three labels. Background is 0, unknown is 128 and foreground is 255. A separate grayscale guide tells the estimator where brightness changes abruptly.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::contrib::imaging::matte;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mask = Image::from_vec(4, 1, PixelFormat::Gray8, vec![0, 128, 128, 255])?;
    let flat = Image::zeros(4, 1, PixelFormat::Gray8)?;
    let edge = Image::from_vec(4, 1, PixelFormat::Gray8, vec![0, 0, 255, 255])?;
    let smooth = matte(flat.view(), mask.view(), 12, 10.0)?;
    let sharp = matte(edge.view(), mask.view(), 12, 10.0)?;
    println!("{:?} vs {:?}", smooth.as_bytes(), sharp.as_bytes());
    assert_eq!(smooth.as_bytes(), [0, 85, 170, 255]);
    assert_eq!(sharp.as_bytes(), [0, 0, 255, 255]);
    Ok(())
}
```

**Check your result.** Each pass replaces uncertain values with a weighted average of their neighbors. On the flat guide the values approach a linear ramp. At a sharp edge the guide suppresses diffusion across the brightness change. Both endpoints stay fixed.

**Try it.** Increase the range parameter from 10 to 1000 on the second call. The sharp result should move toward the smooth one. On a larger image, compare 12 and 100 iterations. More passes let the seeds influence pixels farther away and increase runtime.
