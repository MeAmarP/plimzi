//! Experimental single-call Linux adapters. The trusted worker executable
//! must match the requested provider. No shared SDK state or CPU fallback.
//! Each call starts a new worker, streams active Gray8 rows and waits for EOF.
use crate::core::{Image, ImageError, ImageView, PixelFormat};
use crate::imgproc::backend::{BackendError, Transfer};
use std::{
    io::{Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
};

/// The separate reference worker is for testing transport and scalar parity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Cann(u16),
    FastCv,
    CpuReference,
}

#[derive(Clone, Copy, Debug)]
pub enum Operation<'a> {
    /// Saturated pixelwise addition. Both views must have the same shape.
    Add(ImageView<'a>),
    /// Replicated 3×3 binomial blur.
    Blur,
    /// 2×2 area average, decimating by two on each axis.
    Half,
}

/// Bytes crossing the process boundary and estimated accelerator payload.
/// Initialization, allocation, driver copies and scratch are excluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Payload {
    pub stdin: usize,
    pub stdout: usize,
    pub device: Transfer,
}

impl Provider {
    /// Requests are limited to 16 megapixels. FastCV and its reference
    /// require widths divisible by 32 and even heights of at least 16.
    pub fn payload(self, input: ImageView<'_>, op: Operation<'_>) -> Result<Payload, BackendError> {
        let (w, h) = (input.width(), input.height());
        let n = w * h;
        if input.format() != PixelFormat::Gray8 || n > 16 * 1024 * 1024 {
            return Err(BackendError::Unsupported);
        }
        match op {
            Operation::Add(rhs) => {
                if self == Self::FastCv {
                    return Err(BackendError::Unsupported);
                }
                if (rhs.width(), rhs.height(), rhs.format()) != (w, h, input.format()) {
                    return Err(ImageError::ShapeMismatch.into());
                }
                // Float addition on the NPU avoids wrapping u8 arithmetic.
                let device = if matches!(self, Self::Cann(_)) {
                    Transfer::Copy {
                        upload_bytes: 8 * n,
                        download_bytes: 4 * n,
                    }
                } else {
                    Transfer::Host
                };
                Ok(Payload {
                    stdin: 2 * n,
                    stdout: n,
                    device,
                })
            }
            Operation::Blur | Operation::Half => {
                if matches!(self, Self::Cann(_)) || w % 32 != 0 || h < 16 || h % 2 != 0 {
                    return Err(BackendError::Unsupported);
                }
                let stdout = if matches!(op, Operation::Half) {
                    n / 4
                } else {
                    n
                };
                Ok(Payload {
                    stdin: n,
                    stdout,
                    device: Transfer::Host,
                })
            }
        }
    }

    /// Run a trusted absolute executable path synchronously. This is for
    /// offline verification. Apply a process timeout externally if needed.
    pub fn run(
        self,
        worker: &Path,
        input: ImageView<'_>,
        op: Operation<'_>,
    ) -> Result<Image, BackendError> {
        self.payload(input, op)?;
        if !worker.is_absolute() {
            return Err(ImageError::InvalidParameter.into());
        }
        let (provider, device) = match self {
            Self::Cann(d) => ("cann", d),
            Self::FastCv => ("fastcv", 0),
            Self::CpuReference => ("cpu", 0),
        };
        let (operation, scale) = match op {
            Operation::Add(_) => ("add", 1),
            Operation::Blur => ("blur", 1),
            Operation::Half => ("half", 2),
        };
        let (w, h) = (input.width(), input.height());
        let mut out = Image::zeros(w / scale, h / scale, PixelFormat::Gray8)?;
        let mut child = Worker(
            Command::new(worker)
                .args([
                    provider,
                    operation,
                    &w.to_string(),
                    &h.to_string(),
                    &device.to_string(),
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .map_err(BackendError::Spawn)?,
        );
        {
            let mut sink = child.0.stdin.take().ok_or(BackendError::InvalidOutput)?;
            let mut send = |view: ImageView<'_>| {
                for y in 0..h {
                    sink.write_all(view.row(y).unwrap()).map_err(device_error)?;
                }
                Ok::<_, BackendError>(())
            };
            send(input)?;
            if let Operation::Add(rhs) = op {
                send(rhs)?;
            }
        }
        let mut source = child.0.stdout.take().ok_or(BackendError::InvalidOutput)?;
        let received = source.read_exact(out.as_bytes_mut());
        if received.is_ok() && source.read(&mut [0]).map_err(device_error)? != 0 {
            return Err(BackendError::InvalidOutput);
        }
        drop(source);
        let status = child.0.wait().map_err(device_error)?;
        if !status.success() {
            return Err(BackendError::Device(format!(
                "{provider} worker exited with {status}"
            )));
        }
        received.map_err(|_| BackendError::InvalidOutput)?;
        Ok(out)
    }
}

fn device_error(e: std::io::Error) -> BackendError {
    BackendError::Device(e.to_string())
}

// Reap even on a short write or malformed output.
struct Worker(Child);
impl Drop for Worker {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[test]
fn estimates_packed_transfers_and_rejects_unsupported_layouts() {
    let gray = Image::zeros(33, 16, PixelFormat::Gray8).unwrap();
    let v = gray.view().crop(1, 0, 32, 16).unwrap();
    let add = Operation::Add(v);
    assert_eq!(
        Provider::Cann(0).payload(v, add).unwrap(),
        Payload {
            stdin: 1024,
            stdout: 512,
            device: Transfer::Copy {
                upload_bytes: 4096,
                download_bytes: 2048
            }
        }
    );
    assert_eq!(
        Provider::FastCv.payload(v, Operation::Half).unwrap().stdout,
        128
    );
    assert!(Provider::FastCv.payload(v, add).is_err());
    assert!(
        Provider::FastCv
            .payload(gray.view(), Operation::Blur)
            .is_err()
    );
    assert!(Provider::Cann(0).payload(v, Operation::Half).is_err());
    assert!(Provider::Cann(0).payload(gray.view(), add).is_err());
    assert!(
        Provider::FastCv
            .run(Path::new("worker"), v, Operation::Half)
            .is_err()
    );
}
