# 7. Choose a device and measure transfer costs

**Goal** — run grayscale with explicit device selection and compare every output byte with the CPU reference. This lesson targets x86-64 Linux. It is optional.

In the lab run `cargo add plimzi --path ../plimzi --features cuda`. Actual GPU execution needs an NVIDIA GPU, a compatible driver, and the CUDA 12.8 runtime compiler libraries `libnvrtc.so.12` and `libnvrtc-builtins.so.12.8` in trusted loader locations. Verify device visibility with `nvidia-smi`. A machine without the libraries will exercise the unavailable-device branch.

```rust
use plimzi::core::{Image, PixelFormat};
use plimzi::cuda::Cuda;
use plimzi::imgproc::{backend::{self, BackendError, Fallback, GrayscaleBackend}, grayscale};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frame = Image::from_vec(2, 1, PixelFormat::Rgb8, vec![255, 0, 0, 0, 255, 0])?;
    let expected = grayscale(frame.view())?;
    let gpu = match Cuda::new(0) {
        Ok(device) => device,
        Err(BackendError::Unsupported) => {
            println!("CUDA libraries unavailable. CPU result {:?}", expected.as_bytes());
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    println!("{} {:?}", gpu.device(), gpu.transfer(frame.view()));
    let actual = backend::grayscale(frame.view(), &gpu, Fallback::Never)?;
    assert_eq!(actual, expected);
    Ok(())
}
```

**Check your result.** On a supported GPU you should see a six-byte upload and two-byte download. `Fallback::Never` ensures any failure during conversion is visible. If your deployment permits CPU retries, `ScalarIfUnsupported` handles unsupported layouts. Initialization and device failures still require explicit handling.

**Try it.** In the Plimzi checkout run these commands with the same library path.

```sh
cargo test -p plimzi-cuda --features cuda -- --ignored --nocapture
cargo bench --features cuda --bench cuda
cargo bench --features parallel --bench grayscale
```

The hardware test must print the device name and pass. Unlike the tutorial's first program it will fail if a working GPU is missing. The benchmarks check results before timing. Compare medians and p95 across repeated runs. This implementation copies pixels each call. For short operations, packing and transfers can cost more than the arithmetic. Reuse a device handle outside the frame loop to avoid recompiling the kernel.

## Interpret motion output

Use the same device for a small translation experiment. Replace the program in the lab with the following. The second view starts two pixels farther to the right in the same buffer. A feature in the first view therefore appears two pixels **left** in the second.

```rust
use plimzi::core::{ImageView, PixelFormat};
use plimzi::cuda::{Cuda, Operation, decode_flow};
use plimzi::imgproc::backend::BackendError;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = match Cuda::new(0) {
        Ok(gpu) => gpu,
        Err(BackendError::Unsupported) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let pixels: Vec<u8> = (0..96).map(|i| ((i*i + 31*i) % 251) as u8).collect();
    let a = ImageView::from_bytes(10, 8, PixelFormat::Gray8, 12, &pixels)?;
    let b = ImageView::from_bytes(10, 8, PixelFormat::Gray8, 12, &pixels[2..])?;
    let flow = gpu.run(a, Operation::Flow { next: b, search: 3 })?;
    let row = flow.view().row(4).unwrap();
    assert_eq!(decode_flow(row[5]), Some((-2, 0)));
    assert_eq!(decode_flow(row[0]), None);
    Ok(())
}
```

The flow raster stores two signed components in one byte. Decode it before using the numbers as motion vectors. The 3×3 window crosses the image boundary at column zero, so there is no measurement. Stereo uses the opposite sign convention, left minus right, and reserves 255 for incomplete windows.
