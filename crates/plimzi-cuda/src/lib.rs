//! NVIDIA CUDA implementation. This adapter requires the CUDA driver and NVRTC
//! 12.8 shared libraries at runtime. No native toolkit is linked into the facade.
#![cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
#![deny(unsafe_op_in_unsafe_fn)]

use cudarc::{
    driver::{self, CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc,
};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::backend::{BackendError, GrayscaleBackend, Transfer};
use std::sync::Arc;

/// One primary context and a cached kernel compiled from the bundled source.
pub struct Cuda {
    context: Arc<CudaContext>,
    kernel: CudaFunction,
    name: String,
}

/// Every call uploads active rows and downloads a packed result.
#[derive(Clone, Copy, Debug)]
pub enum Operation<'a> {
    Grayscale,
    BoxBlur,
    Resize { width: usize, height: usize },
    Add(ImageView<'a>),
    Threshold(u8),
}

fn device_error(e: impl std::fmt::Display) -> BackendError {
    BackendError::Device(e.to_string())
}

fn packed(view: ImageView<'_>) -> Result<Image, BackendError> {
    let mut image = Image::zeros(view.width(), view.height(), view.format())?;
    image.view_mut().copy_from(view)?;
    Ok(image)
}

struct Plan {
    width: usize,
    height: usize,
    format: PixelFormat,
    op: u32,
    parameter: u32,
    transfer: Transfer,
}

fn plan(input: ImageView<'_>, operation: Operation<'_>) -> Result<Plan, BackendError> {
    let (w, h, f) = (input.width(), input.height(), input.format());
    let bytes = Image::byte_len(w, h, f)?;
    let (width, height, format, op, parameter) = match operation {
        Operation::Grayscale => (w, h, PixelFormat::Gray8, 0, 0),
        Operation::BoxBlur => (w, h, f, 1, 0),
        Operation::Resize { width, height } => (width, height, f, 2, 0),
        Operation::Add(rhs) => {
            if (rhs.width(), rhs.height(), rhs.format()) != (w, h, f) {
                return Err(ImageError::ShapeMismatch.into());
            }
            (w, h, f, 3, 0)
        }
        Operation::Threshold(cutoff) => {
            if f != PixelFormat::Gray8 {
                return Err(ImageError::UnsupportedFormat.into());
            }
            (w, h, f, 4, u32::from(cutoff))
        }
    };
    let download_bytes = Image::byte_len(width, height, format)?;
    // Bound all kernel indices and the final, partially occupied thread block.
    if bytes.max(download_bytes) > i32::MAX as usize {
        return Err(BackendError::Unsupported);
    }
    let upload_bytes = if matches!(operation, Operation::Add(_)) {
        2 * bytes
    } else {
        bytes
    };
    Ok(Plan {
        width,
        height,
        format,
        op,
        parameter,
        transfer: Transfer::Copy {
            upload_bytes,
            download_bytes,
        },
    })
}

impl Cuda {
    /// Selects a device by ordinal. Initialization is explicit and never
    /// substitutes CPU computation. Requires a trusted native library path.
    pub fn new(ordinal: usize) -> Result<Self, BackendError> {
        // SAFETY: probes only the standard CUDA driver and NVRTC library names
        // using the system loader, before any CUDA calls on this path.
        if !unsafe { driver::sys::is_culib_present() && nvrtc::sys::is_culib_present() } {
            return Err(BackendError::Unsupported);
        }
        if ordinal > i32::MAX as usize {
            return Err(BackendError::Unsupported);
        }
        let context = CudaContext::new(ordinal).map_err(device_error)?;
        let name = context.name().map_err(device_error)?;
        let ptx = nvrtc::compile_ptx(include_str!("image.cu")).map_err(device_error)?;
        let module = context.load_module(ptx).map_err(device_error)?;
        let kernel = module.load_function("image_kernel").map_err(device_error)?;
        Ok(Self {
            context,
            kernel,
            name,
        })
    }

    /// Estimates payload bytes only. Device allocator and compilation costs are excluded.
    pub fn transfers(
        &self,
        input: ImageView<'_>,
        op: Operation<'_>,
    ) -> Result<Transfer, BackendError> {
        Ok(plan(input, op)?.transfer)
    }

    pub fn run(
        &self,
        input: ImageView<'_>,
        operation: Operation<'_>,
    ) -> Result<Image, BackendError> {
        let p = plan(input, operation)?;
        let mut result = Image::zeros(p.width, p.height, p.format)?;
        let stream = self.context.default_stream();
        let first = packed(input)?;
        let second = match operation {
            Operation::Add(view) => Some(packed(view)?),
            _ => None,
        };
        let a = stream.memcpy_stod(first.as_bytes()).map_err(device_error)?;
        let b = second
            .as_ref()
            .map(|img| stream.memcpy_stod(img.as_bytes()))
            .transpose()
            .map_err(device_error)?;
        let len = result.as_bytes().len();
        let mut dst = stream.alloc_zeros::<u8>(len).map_err(device_error)?;
        let (w, h, c) = (
            input.width() as u32,
            input.height() as u32,
            input.format().channels() as u32,
        );
        let (ow, n) = (p.width as u32, len as u32);
        let mut launch = stream.launch_builder(&self.kernel);
        launch
            .arg(&a)
            .arg(b.as_ref().unwrap_or(&a))
            .arg(&mut dst)
            .arg(&w)
            .arg(&h)
            .arg(&c)
            .arg(&ow)
            .arg(&n)
            .arg(&p.op)
            .arg(&p.parameter);
        // SAFETY: the signature matches image.cu (three device pointers then
        // seven u32s). plan validates both layouts and the kernel guards i<n.
        // Inputs are read-only, the output is disjoint, and all copies and
        // kernel work are ordered on the same stream through synchronization.
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }.map_err(device_error)?;
        stream
            .memcpy_dtoh(&dst, result.as_bytes_mut())
            .map_err(device_error)?;
        stream.synchronize().map_err(device_error)?;
        Ok(result)
    }
}
impl GrayscaleBackend for Cuda {
    fn device(&self) -> &str {
        &self.name
    }
    fn transfer(&self, input: ImageView<'_>) -> Option<Transfer> {
        self.transfers(input, Operation::Grayscale).ok()
    }
    fn convert(&self, input: ImageView<'_>) -> Result<Image, BackendError> {
        self.run(input, Operation::Grayscale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_layouts_without_a_driver() {
        let a = ImageView::from_bytes(1, 1, PixelFormat::Rgb8, 3, &[1, 2, 3]).unwrap();
        assert!(plan(a, Operation::Threshold(3)).is_err());
        assert!(
            plan(
                a,
                Operation::Resize {
                    width: 0,
                    height: 1
                }
            )
            .is_err()
        );
        assert!(matches!(
            plan(
                a,
                Operation::Resize {
                    width: 1 << 30,
                    height: 1
                }
            ),
            Err(BackendError::Unsupported)
        ));
        assert_eq!(
            plan(a, Operation::Add(a)).unwrap().transfer,
            Transfer::Copy {
                upload_bytes: 6,
                download_bytes: 3
            }
        );
    }
    #[test]
    #[ignore = "requires an NVIDIA GPU, CUDA driver and NVRTC 12.8"]
    fn cuda_matches_scalar_on_padded_crops() {
        let gpu = Cuda::new(0).unwrap();
        println!("testing {}", gpu.device());
        for f in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let bytes: Vec<_> = (0..272 * 37).map(|i| (i * 137 + 3) as u8).collect();
            let src = ImageView::from_bytes(67, 37, f, 272, &bytes).unwrap();
            for view in [
                src.crop(1, 2, 63, 34).unwrap(),
                src.crop(0, 0, 1, 1).unwrap(),
            ] {
                assert_eq!(
                    gpu.convert(view).unwrap(),
                    plimzi_imgproc::grayscale(view).unwrap()
                );
                assert_eq!(
                    gpu.run(view, Operation::BoxBlur).unwrap(),
                    plimzi_imgproc::box_blur_3x3(view).unwrap()
                );
                assert_eq!(
                    gpu.run(
                        view,
                        Operation::Resize {
                            width: 31,
                            height: 49
                        }
                    )
                    .unwrap(),
                    plimzi_imgproc::resize_nearest(view, 31, 49).unwrap()
                );
                let rhs = src.crop(0, 0, view.width(), view.height()).unwrap();
                assert_eq!(
                    gpu.run(view, Operation::Add(rhs)).unwrap(),
                    plimzi_core::add(view, rhs).unwrap()
                );
                if f == PixelFormat::Gray8 {
                    assert_eq!(
                        gpu.run(view, Operation::Threshold(128)).unwrap(),
                        plimzi_imgproc::threshold(view, 128).unwrap()
                    );
                }
            }
        }
    }
}
