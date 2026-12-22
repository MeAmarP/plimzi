# 27. Remove periodic stripes in the Fourier domain

**Goal** — isolate a repeating pattern while retaining the average brightness. Use the default features.

Our image alternates between 60 and 140 every other column. That creates a constant component of 100 and a stripe component at half a cycle per pixel. The first Fourier coefficient holds the sum of all pixels.

```rust
use plimzi::core::{Image, PixelFormat::Gray8};
use plimzi::imgproc::frequency::{Pass, Response, Spectrum};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let photo = Image::from_vec(8, 4, Gray8, [60, 140].repeat(16))?;
    let mut low = Spectrum::forward(photo.view())?;
    assert_eq!(low.shape(), [8, 4]);
    assert_eq!(low.coefficients()[0], (3200., 0.));
    low.filter(Pass::Low, Response::Ideal, 0.25)?;
    let clean = low.image()?;
    assert_eq!(clean.as_bytes(), &[100; 32]);

    // Suppress the stripe frequency without cutting the entire high band.
    let mut selective = Spectrum::forward(photo.view())?;
    selective.notch_reject([0.5, 0.0], 0.02)?;
    assert_eq!(selective.image()?.as_bytes(), clean.as_bytes());

    let mut high = Spectrum::forward(photo.view())?;
    high.filter(Pass::High, Response::Ideal, 0.25)?;
    let detail = high.inverse()?;
    for ((&base, &residual), &original) in clean.as_bytes().iter()
        .zip(&detail).zip(photo.as_bytes()) {
        assert!((f64::from(base) + residual - f64::from(original)).abs() < 1e-9);
    }
    println!("signed detail {:?}", &detail[..4]);
    Ok(())
}
```

**Check your result.** The detail alternates between −40 and +40. Calling `image()` for this component would clip the negative samples to zero. Use `inverse()` to keep both signs.

**Try it.** Replace both ideal responses with `Response::Gaussian` and inspect the residual stripes. Compare the two signed inverses before rounding. On a photograph, `magnitude()` shows the log spectrum with the origin in the center. A radial low pass also blurs edges. A narrow `Pass::Reject { upper: 0.51 }` with cutoff 0.49 preserves more frequencies.

The notch targets variation along x. It also rejects the conjugate peak needed to keep the result real. At the Nyquist frequency of 0.5 the two peaks coincide. Change the center to `[0.0, 0.5]` and observe why the stripe test fails.

The FFT extends each dimension to the next power of two using zeros. Filtering wraps on that padded domain. Inspect borders separately and remember that sharp frequency cutoffs can produce ringing.
