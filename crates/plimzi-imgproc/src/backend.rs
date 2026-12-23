//! Explicit backend selection for grayscale conversion. The default
//! [crate::grayscale] function always uses the scalar reference.
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};

/// Cost of accessing an input and returning its result to host memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transfer {
    Host,
    Copy {
        upload_bytes: usize,
        download_bytes: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fallback {
    Never,
    ScalarIfUnsupported,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum BackendError {
    Unsupported,
    Image(ImageError),
    Spawn(std::io::Error),
    WorkerPanicked,
    Device(String),
    InvalidOutput,
}
impl From<ImageError> for BackendError {
    fn from(e: ImageError) -> Self {
        Self::Image(e)
    }
}
impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported => f.write_str("backend does not support this input"),
            Self::Image(e) => e.fmt(f),
            Self::Spawn(e) => e.fmt(f),
            Self::WorkerPanicked => f.write_str("a conversion worker panicked"),
            Self::Device(message) => f.write_str(message),
            Self::InvalidOutput => f.write_str("backend returned incompatible output"),
        }
    }
}
impl std::error::Error for BackendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Image(e) => Some(e),
            Self::Spawn(e) => Some(e),
            _ => None,
        }
    }
}

/// Implementations must honor the reference luma, rounding and stride rules.
pub trait GrayscaleBackend {
    fn device(&self) -> &str;
    /// None declares an unsupported layout. The estimate excludes scratch buffers.
    fn transfer(&self, input: ImageView<'_>) -> Option<Transfer>;
    fn convert(&self, input: ImageView<'_>) -> Result<Image, BackendError>;
}

/// Only unsupported layouts trigger an opted-in fallback. Runtime, device and
/// invalid-output errors always reach the caller.
pub fn grayscale(
    input: ImageView<'_>,
    backend: &dyn GrayscaleBackend,
    fallback: Fallback,
) -> Result<Image, BackendError> {
    let result = match backend.transfer(input) {
        Some(_) => backend.convert(input),
        None => Err(BackendError::Unsupported),
    };
    let image = match result {
        Err(BackendError::Unsupported) if fallback == Fallback::ScalarIfUnsupported => {
            crate::grayscale(input)?
        }
        other => other?,
    };
    let view = image.view();
    if (view.width(), view.height(), view.format())
        != (input.width(), input.height(), PixelFormat::Gray8)
    {
        return Err(BackendError::InvalidOutput);
    }
    Ok(image)
}

/// CPU row partitioning with scoped threads, capped by available parallelism
/// and input height. A single partition runs without spawning a worker.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug)]
pub struct ThreadedCpu(pub std::num::NonZeroUsize);

#[cfg(feature = "parallel")]
impl GrayscaleBackend for ThreadedCpu {
    fn device(&self) -> &str {
        "CPU"
    }
    fn transfer(&self, _: ImageView<'_>) -> Option<Transfer> {
        Some(Transfer::Host)
    }
    fn convert(&self, input: ImageView<'_>) -> Result<Image, BackendError> {
        use plimzi_core::ImageViewMut;
        use std::thread;
        let (w, h) = (input.width(), input.height());
        if self.0.get() == 1 || h == 1 {
            return Ok(crate::grayscale(input)?);
        }
        let count = self
            .0
            .get()
            .min(h)
            .min(thread::available_parallelism().map_or(1, usize::from));
        if count == 1 {
            return Ok(crate::grayscale(input)?);
        }
        let rows = h.div_ceil(count);
        let mut image = Image::zeros(w, h, PixelFormat::Gray8)?;
        thread::scope(|scope| -> Result<(), BackendError> {
            let mut handles = Vec::with_capacity(count);
            let mut result = Ok(());
            for (i, part) in image.as_bytes_mut().chunks_mut(w * rows).enumerate() {
                let task = move || {
                    let height = part.len() / w;
                    let source = input.crop(0, i * rows, w, height)?;
                    let dst = ImageViewMut::from_bytes(w, height, PixelFormat::Gray8, w, part)?;
                    crate::grayscale_into(source, dst)
                };
                match thread::Builder::new().spawn_scoped(scope, task) {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        result = Err(BackendError::Spawn(error));
                        break;
                    }
                }
            }
            for handle in handles {
                let worker = handle
                    .join()
                    .map_err(|_| BackendError::WorkerPanicked)
                    .and_then(|v| v.map_err(BackendError::Image));
                result = result.and(worker);
            }
            result
        })?;
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Adapter(bool);
    impl GrayscaleBackend for Adapter {
        fn device(&self) -> &str {
            "test"
        }
        fn transfer(&self, _: ImageView<'_>) -> Option<Transfer> {
            self.0.then_some(Transfer::Host)
        }
        fn convert(&self, _: ImageView<'_>) -> Result<Image, BackendError> {
            Err(BackendError::WorkerPanicked)
        }
    }

    #[test]
    fn fallback_requires_opt_in_and_never_hides_failures() {
        let image = Image::zeros(1, 1, PixelFormat::Gray8).unwrap();
        assert!(matches!(
            grayscale(image.view(), &Adapter(false), Fallback::Never),
            Err(BackendError::Unsupported)
        ));
        assert_eq!(
            grayscale(image.view(), &Adapter(false), Fallback::ScalarIfUnsupported).unwrap(),
            image
        );
        assert!(matches!(
            grayscale(image.view(), &Adapter(true), Fallback::ScalarIfUnsupported),
            Err(BackendError::WorkerPanicked)
        ));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn threaded_conversion_matches_strided_scalar_reference() {
        for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let bytes: Vec<_> = (0..41 * 13).map(|i| (i * 13) as u8).collect();
            let view = ImageView::from_bytes(10, 13, format, 41, &bytes)
                .unwrap()
                .crop(2, 1, 7, 11)
                .unwrap();
            for n in [1, 3, 64] {
                let backend = ThreadedCpu(n.try_into().unwrap());
                assert_eq!(
                    grayscale(view, &backend, Fallback::Never).unwrap(),
                    crate::grayscale(view).unwrap()
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
mod simd;
#[cfg(feature = "simd")]
pub use simd::Simd;
