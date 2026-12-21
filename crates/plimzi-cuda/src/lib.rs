//! NVIDIA CUDA implementation. This adapter requires the CUDA driver and NVRTC
//! 12.8 shared libraries at runtime. No native toolkit is linked into the facade.
#![cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
#![deny(unsafe_op_in_unsafe_fn)]

use cudarc::{
    driver::{self, CudaContext, CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc,
};
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::ContrastStage;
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
    /// One binomial pyramid step with replicated edges and ceiling half dimensions.
    PyrDown,
    /// Gray8 single-scale detector with up to 256 contrast tests.
    Cascade(&'a [ContrastStage]),
    Resize {
        width: usize,
        height: usize,
    },
    Add(ImageView<'a>),
    Threshold(u8),
    /// Gray8 absolute difference from a frozen background, strictly above cutoff.
    Foreground {
        background: ImageView<'a>,
        cutoff: u8,
    },
    /// Gray8 FAST-9 scores after 3×3 nonmaximum suppression.
    Fast9(u8),
    /// Gray8 rectified 3×3 SAD, disparities 0..=254. Border sentinel 255.
    Stereo {
        right: ImageView<'a>,
        maximum: u8,
    },
    /// 3×3 SAD flow on Gray8 with search <= 7. Unpack with [decode_flow].
    Flow {
        next: ImageView<'a>,
        search: u8,
    },
}

impl<'a> Operation<'a> {
    fn second(self) -> Option<ImageView<'a>> {
        match self {
            Self::Add(rhs)
            | Self::Foreground {
                background: rhs, ..
            }
            | Self::Stereo { right: rhs, .. }
            | Self::Flow { next: rhs, .. } => Some(rhs),
            _ => None,
        }
    }
}

/// Unpacks (dx,dy) in pixels. Each nibble stores a displacement plus seven.
/// A nibble of 15 indicates an incomplete window.
pub fn decode_flow(byte: u8) -> Option<(i8, i8)> {
    let (x, y) = (byte & 15, byte >> 4);
    (x != 15 && y != 15).then_some((x as i8 - 7, y as i8 - 7))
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
    if let Some(rhs) = operation.second() {
        if (rhs.width(), rhs.height(), rhs.format()) != (w, h, f) {
            return Err(ImageError::ShapeMismatch.into());
        }
    }
    if f != PixelFormat::Gray8
        && matches!(
            operation,
            Operation::Cascade(_)
                | Operation::Fast9(_)
                | Operation::Foreground { .. }
                | Operation::Stereo { .. }
                | Operation::Flow { .. }
                | Operation::Threshold(_)
        )
    {
        return Err(ImageError::UnsupportedFormat.into());
    }
    let (width, height, format, op, parameter) = match operation {
        Operation::Grayscale => (w, h, PixelFormat::Gray8, 0, 0),
        Operation::Cascade(stages) => {
            ContrastStage::validate(stages)?;
            (w, h, f, 10, stages.len() as u32)
        }
        Operation::PyrDown => (w.div_ceil(2), h.div_ceil(2), f, 9, 0),
        Operation::BoxBlur => (w, h, f, 1, 0),
        Operation::Resize { width, height } => (width, height, f, 2, 0),
        Operation::Add(_) => (w, h, f, 3, 0),
        Operation::Threshold(cutoff) => (w, h, f, 4, u32::from(cutoff)),
        Operation::Foreground { cutoff, .. } => (w, h, f, 5, u32::from(cutoff)),
        Operation::Fast9(t) => (w, h, f, 6, u32::from(t)),
        Operation::Stereo { maximum, .. } => {
            if w < 3 || h < 3 || maximum == 255 || usize::from(maximum) >= w {
                return Err(ImageError::InvalidParameter.into());
            }
            (w, h, f, 7, u32::from(maximum))
        }
        Operation::Flow { search, .. } => {
            if w < 3 || h < 3 || search > 7 || usize::from(search) >= w.max(h) {
                return Err(ImageError::InvalidParameter.into());
            }
            (w, h, f, 8, u32::from(search))
        }
    };
    let download_bytes = Image::byte_len(width, height, format)?;
    // Bound all kernel indices and the final, partially occupied thread block.
    if bytes.max(download_bytes) > i32::MAX as usize {
        return Err(BackendError::Unsupported);
    }
    let upload_bytes = if let Operation::Cascade(stages) = operation {
        bytes + 6 * stages.len()
    } else if operation.second().is_some() {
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
        let ptx = nvrtc::compile_ptx(concat!(
            include_str!("raster.cuh"),
            "\n",
            include_str!("motion.cuh"),
            "\n",
            include_str!("image.cu")
        ))
        .map_err(device_error)?;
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
        let second = operation.second().map(packed).transpose()?;
        let a = stream.memcpy_stod(first.as_bytes()).map_err(device_error)?;
        let mut model = Vec::new();
        let extra = if let Operation::Cascade(stages) = operation {
            for stage in stages {
                model.extend(stage.positive);
                model.extend(stage.negative);
                model.extend((stage.minimum + 255).to_le_bytes());
            }
            Some(model.as_slice())
        } else {
            second.as_ref().map(Image::as_bytes)
        };
        let b = extra
            .map(|bytes| stream.memcpy_stod(bytes))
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
        // For a cascade, b holds exactly six bytes per validated stage.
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
                assert_eq!(
                    gpu.run(view, Operation::PyrDown).unwrap(),
                    plimzi_imgproc::pyr_down(view).unwrap()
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

#[test]
fn rejects_out_of_range_flow_search_before_launch() {
    let input = ImageView::from_bytes(9, 3, PixelFormat::Gray8, 9, &[0; 27]).unwrap();
    assert!(
        plan(
            input,
            Operation::Flow {
                next: input,
                search: 8
            }
        )
        .is_err()
    );
    assert_eq!(decode_flow(255), None);
    assert_eq!(decode_flow(0x77), Some((0, 0)));
}

#[test]
#[ignore = "requires an NVIDIA GPU, CUDA driver and NVRTC 12.8"]
fn compares_motion_and_corners_to_cpu() {
    let gpu = Cuda::new(0).unwrap();
    let pixels: Vec<_> = (0..41 * 32)
        .map(|i| ((19 * i * i + 91 * i + 37) % 251) as u8)
        .collect();
    let a = ImageView::from_bytes(36, 32, PixelFormat::Gray8, 41, &pixels).unwrap();
    let b = ImageView::from_bytes(36, 32, PixelFormat::Gray8, 41, &pixels[2..]).unwrap();
    let mask = gpu
        .run(
            a,
            Operation::Foreground {
                background: b,
                cutoff: 22,
            },
        )
        .unwrap();
    assert_eq!(
        mask,
        plimzi_video::Background::new(b)
            .unwrap()
            .apply(a, 0., 22)
            .unwrap()
    );
    let scores = gpu.run(a, Operation::Fast9(10)).unwrap();
    let mut reference = Image::zeros(36, 32, PixelFormat::Gray8).unwrap();
    let corners = plimzi_features::Detector::Fast9 { threshold: 10 }
        .detect(a, 0., usize::MAX)
        .unwrap();
    assert!(!corners.is_empty());
    for p in corners {
        reference.as_bytes_mut()[p.y * 36 + p.x] = p.score as u8;
    }
    assert_eq!(scores, reference);
    for second in [a, b] {
        let stereo = gpu
            .run(
                a,
                Operation::Stereo {
                    right: second,
                    maximum: 10,
                },
            )
            .unwrap();
        let flow = gpu
            .run(
                a,
                Operation::Flow {
                    next: second,
                    search: 3,
                },
            )
            .unwrap();
        let expected = plimzi_geometry::stereo(a, second, 10, 1).unwrap();
        let shifts = plimzi_video::dense_flow(a, second, 1, 3).unwrap();
        for (i, (&byte, &pair)) in stereo.as_bytes().iter().zip(flow.as_bytes()).enumerate() {
            assert_eq!(byte, expected[i].unwrap_or(255) as u8);
            assert_eq!(
                decode_flow(pair),
                shifts[i].map(|v| (v.dx as i8, v.dy as i8))
            );
        }
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU, CUDA driver and NVRTC 12.8"]
fn contrast_cascade_matches_scalar_and_counts_model_bytes() {
    let gpu = Cuda::new(0).unwrap();
    let pixels: Vec<u8> = (0..37 * 29)
        .map(|i| ((i * 29 + i * i) % 251) as u8)
        .collect();
    let view = ImageView::from_bytes(30, 29, PixelFormat::Gray8, 37, &pixels).unwrap();
    let stages = [
        ContrastStage {
            positive: [1, 1],
            negative: [0, 0],
            minimum: 32,
        },
        ContrastStage {
            positive: [1, 1],
            negative: [2, 1],
            minimum: -7,
        },
    ];
    let op = Operation::Cascade(&stages);
    let reference = plimzi_imgproc::contrast_cascade(view, &stages).unwrap();
    assert!(reference.as_bytes().contains(&255));
    assert_eq!(gpu.run(view, op).unwrap(), reference);
    assert_eq!(
        gpu.transfers(view, op).unwrap(),
        Transfer::Copy {
            upload_bytes: 30 * 29 + 12,
            download_bytes: 30 * 29
        }
    );
}
