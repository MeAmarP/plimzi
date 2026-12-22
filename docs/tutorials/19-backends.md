# 19. Compare CPU and GPU results

On Linux or Windows run `cargo add plimzi --path ../plimzi --features simd,gpu`.
This lesson always tests SIMD. It prints available hardware names and
uses a GPU only if you select one with the `PLIMZI_GPU` environment variable.

```rust
use plimzi::{
    core::{Image, PixelFormat},
    gpu::Gpu,
    imgproc::{self, backend::{self, Fallback, GrayscaleBackend, Simd, Transfer}},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255].repeat(3);
    let image = Image::from_vec(9, 1, PixelFormat::Rgb8, pixels)?;
    let view = image.view();
    let reference = imgproc::grayscale(view)?;
    assert_eq!(backend::grayscale(view, &Simd, Fallback::Never)?, reference);
    println!("Adapters {:?}", Gpu::devices());
    if let Ok(name) = std::env::var("PLIMZI_GPU") {
        let gpu = Gpu::open(&name)?;
        assert_eq!(gpu.transfer(view), Some(Transfer::Copy {
            upload_bytes: 36, download_bytes: 12,
        }));
        assert_eq!(backend::grayscale(view, &gpu, Fallback::Never)?, reference);
    }
    Ok(())
}
```

Nine pixels exercise one eight-lane block and a tail. The GPU packs four
outputs per word and transfers enough bytes for twelve pixels. On a shell
such as Bash, rerun with `PLIMZI_GPU='exact printed name' cargo run`.
An empty adapter list means no supported hardware was detected.

Try twelve pixels by changing the width and repeat count. Transfer sizes
stay the same. For throughput measurements use the [release benchmark](../../reference/BENCHMARKS.md#host-to-host-backend-comparison)
and reuse the same device across calls.
