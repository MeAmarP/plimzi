//! Optional local inference through an isolated Python interpreter.
use super::{Export, Input, Instances};
use crate::Detection;
use plimzi_core::ImageView;
use std::{
    ffi::OsStr,
    io::{self, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
};

/// Installed Python package used to evaluate the model on CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Onnx,
    TorchScript,
    /// CPU program saved with torch.export.save.
    TorchExport,
    /// OpenCV 4.x with a sibling .cfg file. The graph can apply its
    /// own thresholds and suppression before returning predictions.
    Darknet,
}

/// Persistent batch-one worker. Only load trusted models and Python
/// installations. Inference time and internal runtime memory are unbounded.
/// Dropping the session terminates and reaps the worker.
pub struct Session {
    child: Child,
    size: [usize; 2],
    format: Export,
    pad: u8,
    ready: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Session {
    /// Start a CPU worker. Supply the Python executable from an environment
    /// containing NumPy and the chosen backend. Dimensions are width, height.
    pub fn open(
        python: impl AsRef<OsStr>,
        backend: Backend,
        model: impl AsRef<Path>,
        format: Export,
        size: [usize; 2],
        pad: u8,
    ) -> io::Result<Self> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid YOLO profile or input dimensions",
            )
        };
        if size.iter().any(|v| !(1..=2048).contains(v)) {
            return Err(invalid());
        }
        let (profile, classes) = match format {
            Export::VocGrid => ("voc", 20),
            Export::Segmentation { classes }
                if (1..=255).contains(&classes) && size.iter().all(|n| n % 4 == 0) =>
            {
                ("segment", classes)
            }
            Export::Channels { classes } if (1..=4096).contains(&classes) => ("channels", classes),
            Export::Rows { classes } if (1..=4096).contains(&classes) => ("rows", classes),
            Export::V5Maps if size.iter().all(|n| n % 32 == 0) => ("maps", 80),
            _ => return Err(invalid()),
        };
        let name = match backend {
            Backend::Onnx => "onnx",
            Backend::TorchScript => "torchscript",
            Backend::TorchExport => "torch",
            Backend::Darknet if profile == "rows" => "darknet",
            _ => return Err(invalid()),
        };
        let model = model.as_ref().canonicalize()?;
        if !model.is_file() {
            return Err(invalid());
        }
        let child = Command::new(python)
            .args(["-I", "-u", "-c", include_str!("worker.py"), name])
            .arg(model)
            .arg(profile)
            .args(size.map(|n| n.to_string()))
            .arg(classes.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut session = Self {
            child,
            size,
            format,
            pad,
            ready: true,
        };
        let mut magic = [0; 4];
        session
            .child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut magic)
            .map_err(|_| {
                io::Error::other("YOLO worker startup failed, check model and Python packages")
            })?;
        if &magic != b"YOLO" {
            return Err(io::Error::other("unexpected worker handshake"));
        }
        Ok(session)
    }

    /// Run one frame. A transport failure closes the protocol for this session.
    pub fn detect(
        &mut self,
        image: ImageView<'_>,
        min_score: f32,
        max_iou: f64,
    ) -> io::Result<Vec<Detection>> {
        let (input, values) = self.forward(image, min_score, max_iou)?;
        input
            .decode_export(&values, self.format, min_score, max_iou)
            .map_err(io::Error::other)
    }

    /// Decode individual object masks. The byte limit covers the combined
    /// full-resolution Gray8 mask rasters, excluding network scratch.
    pub fn segment(
        &mut self,
        image: ImageView<'_>,
        min_score: f32,
        max_iou: f64,
        max_bytes: usize,
    ) -> io::Result<Instances> {
        let Export::Segmentation { classes } = self.format else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a segmentation export",
            ));
        };
        let (input, values) = self.forward(image, min_score, max_iou)?;
        input
            .instances(&values, classes, min_score, max_iou, max_bytes)
            .map_err(io::Error::other)
    }

    fn forward(
        &mut self,
        image: ImageView<'_>,
        min_score: f32,
        max_iou: f64,
    ) -> io::Result<(Input, Vec<f32>)> {
        if !self.ready {
            return Err(io::Error::other("YOLO worker unavailable"));
        }
        if !(0.0..=1.).contains(&min_score) || !(0.0..=1.).contains(&max_iou) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "threshold outside 0..=1",
            ));
        }
        let input = Input::new(image, self.size, self.pad).map_err(io::Error::other)?;
        self.ready = false;
        let mut writer = io::BufWriter::new(self.child.stdin.as_mut().unwrap());
        for v in input.samples() {
            writer.write_all(&v.to_le_bytes())?;
        }
        writer.flush()?;
        let reader = self.child.stdout.as_mut().unwrap();
        let mut header = [0; 4];
        reader
            .read_exact(&mut header)
            .map_err(|_| io::Error::other("YOLO inference failed, check worker diagnostics"))?;
        let count = u32::from_le_bytes(header) as usize;
        if count > 16_777_216 {
            return Err(io::Error::other("oversized worker output"));
        }
        let mut values = Vec::with_capacity(count);
        let mut block = [0; 8192];
        while values.len() < count {
            let len = (count - values.len()).min(block.len() / 4) * 4;
            reader.read_exact(&mut block[..len])?;
            values.extend(
                block[..len]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
            );
        }
        self.ready = true;
        Ok((input, values))
    }
}

#[test]
fn rejects_invalid_profiles_before_starting_a_worker() {
    for (backend, format, size) in [
        (Backend::Darknet, Export::VocGrid, [448, 448]),
        (Backend::Onnx, Export::V5Maps, [641, 640]),
        (
            Backend::TorchScript,
            Export::Rows { classes: 0 },
            [640, 640],
        ),
        (Backend::Onnx, Export::VocGrid, [0, 1]),
    ] {
        assert_eq!(
            Session::open("", backend, "", format, size, 114)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
