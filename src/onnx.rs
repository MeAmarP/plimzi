//! Optional in-process CPU inference for trusted YOLO exports.
//! Set ORT_DYLIB_PATH to an absolute path before opening the first session.
//! Runtime and model allocations are independent of the native DNN limits.
use crate::{
    core::ImageView,
    objdetect::{
        Detection,
        yolo::{Export, Input, Instances},
    },
};
use ort::{session::Session, value::TensorRef};
use std::{
    io::{self, Error, ErrorKind},
    path::Path,
};

pub struct Yolo {
    session: Session,
    format: Export,
    size: [usize; 2],
}

fn invalid() -> Error {
    Error::new(
        ErrorKind::InvalidData,
        "expected a batch-one YOLO export matching the requested profile",
    )
}

fn validate(format: Export, [w, h]: [usize; 2], shapes: &[&[i64]]) -> io::Result<()> {
    let ok = match (format, shapes) {
        (Export::Channels { classes }, [[1, c, n]]) => *c == classes as i64 + 4 && *n > 0,
        (Export::Rows { classes }, [[1, n, c]]) => *c == classes as i64 + 5 && *n > 0,
        (Export::Segmentation { classes }, [[1, c, n], [1, 32, y, x]]) => {
            *c == classes as i64 + 36 && *n > 0 && *y == (h / 4) as i64 && *x == (w / 4) as i64
        }
        _ => false,
    };
    if !ok {
        return Err(invalid());
    }
    Ok(())
}

impl Yolo {
    /// Load once and reuse for successive frames. Supports Rows, Channels and Segmentation.
    pub fn open(model: impl AsRef<Path>, format: Export, size: [usize; 2]) -> io::Result<Self> {
        match format {
            Export::Channels { classes: 1..=4096 } | Export::Rows { classes: 1..=4096 } => {}
            Export::Segmentation { classes: 1..=255 } if size.iter().all(|v| v % 4 == 0) => {}
            _ => return Err(invalid()),
        }
        if !size.iter().all(|s| (1..=4096).contains(s)) {
            return Err(invalid());
        }
        let path = std::env::var_os("ORT_DYLIB_PATH").ok_or_else(|| {
            Error::new(
                ErrorKind::NotFound,
                "set ORT_DYLIB_PATH to the ONNX Runtime shared library",
            )
        })?;
        if !Path::new(&path).is_absolute() || !Path::new(&path).is_file() || path.to_str().is_none()
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "expected an absolute ONNX Runtime library path",
            ));
        }
        // The dynamic loader in ort rc.10 panics on library or ABI errors.
        let model = model.as_ref();
        let session = std::panic::catch_unwind(|| Session::builder()?.commit_from_file(model))
            .map_err(|_| Error::other("failed to initialize ONNX Runtime"))?
            .map_err(Error::other)?;
        if session.inputs.len() != 1
            || session.outputs.len()
                != 1 + usize::from(matches!(format, Export::Segmentation { .. }))
        {
            return Err(invalid());
        }
        Ok(Self {
            session,
            format,
            size,
        })
    }

    fn forward(&mut self, view: ImageView<'_>) -> io::Result<(Input, Vec<f32>)> {
        let input = Input::new(view, self.size, 114).map_err(Error::other)?;
        let [w, h] = self.size;
        let tensor =
            TensorRef::from_array_view(([1, 3, h, w], input.samples())).map_err(Error::other)?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(Error::other)?;
        let tensors = (0..outputs.len())
            .map(|i| outputs[i].try_extract_tensor::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(Error::other)?;
        let shapes = tensors
            .iter()
            .map(|(shape, _)| &shape[..])
            .collect::<Vec<_>>();
        validate(self.format, self.size, &shapes)?;
        let mut data = Vec::new();
        for (_, slice) in tensors {
            if slice.len() > 16_777_216 - data.len() {
                return Err(invalid());
            }
            data.try_reserve_exact(slice.len()).map_err(Error::other)?;
            data.extend_from_slice(slice);
        }
        Ok((input, data))
    }

    pub fn detect(
        &mut self,
        view: ImageView<'_>,
        score: f32,
        iou: f64,
    ) -> io::Result<Vec<Detection>> {
        let (input, data) = self.forward(view)?;
        input
            .decode_export(&data, self.format, score, iou)
            .map_err(Error::other)
    }
    pub fn segment(
        &mut self,
        view: ImageView<'_>,
        score: f32,
        iou: f64,
        max_bytes: usize,
    ) -> io::Result<Instances> {
        let Export::Segmentation { classes } = self.format else {
            return Err(invalid());
        };
        let (input, data) = self.forward(view)?;
        input
            .instances(&data, classes, score, iou, max_bytes)
            .map_err(Error::other)
    }
}

#[test]
fn checks_layout_before_flattening() {
    let size = [640, 320];
    let head = Export::Channels { classes: 80 };
    assert!(validate(head, size, &[&[1, 84, 4200]]).is_ok());
    assert!(validate(head, size, &[&[1, 4200, 84]]).is_err());
    assert!(validate(Export::Rows { classes: 80 }, size, &[&[1, 4200, 85]]).is_ok());
    let seg = Export::Segmentation { classes: 80 };
    assert!(validate(seg, size, &[&[1, 116, 4200], &[1, 32, 80, 160]]).is_ok());
    assert!(validate(seg, size, &[&[1, 116, 4200], &[1, 32, 160, 80]]).is_err());
}
