//! Run a YOLO detector on local photographs, loading weights once.
#[cfg(not(target_arch = "wasm32"))]
use plimzi::objdetect::yolo::{
    Export,
    runtime::{Backend, Session},
};
use plimzi::{
    imgcodecs::{DecodeLimits, decode},
    objdetect::{
        tracking::MultiTracker,
        yolo::{Tiny, TinyV3},
    },
};
use std::{
    error::Error,
    fs::File,
    io::{self, Read, Write},
};

enum Detector {
    #[cfg(all(feature = "ort", not(target_arch = "wasm32")))]
    Ort(Box<plimzi::onnx::Yolo>),
    Native(Tiny),
    #[cfg(not(target_arch = "wasm32"))]
    External(Session),
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "expected [--track|--recover] [--runtime BACKEND PROFILE SIDE|--ort PROFILE SIDE] MODEL IMAGE...";
    let first = args.next().ok_or(usage)?;
    let recover = first == "--recover";
    let (path, mut tracker) = if recover || first == "--track" {
        (args.next().ok_or(usage)?, Some(MultiTracker::new(0.25, 2)?))
    } else {
        (first, None)
    };
    let mut previous = None;
    let (mut model, coco) = if path == "--ort" {
        #[cfg(not(all(feature = "ort", not(target_arch = "wasm32"))))]
        return Err("--ort requires feature ort on a native platform".into());
        #[cfg(all(feature = "ort", not(target_arch = "wasm32")))]
        {
            let profile = match args.next().as_deref().and_then(|s| s.to_str()) {
                Some("v8") => Export::Channels { classes: 80 },
                Some("coco") => Export::Rows { classes: 80 },
                _ => return Err("expected --ort v8|coco SIDE MODEL IMAGE...".into()),
            };
            let side = args.next().ok_or(usage)?.to_str().ok_or(usage)?.parse()?;
            (
                Detector::Ort(Box::new(plimzi::onnx::Yolo::open(
                    args.next().ok_or(usage)?,
                    profile,
                    [side, side],
                )?)),
                true,
            )
        }
    } else if path == "--runtime" {
        #[cfg(target_arch = "wasm32")]
        return Err("external workers need a native platform".into());
        #[cfg(not(target_arch = "wasm32"))]
        {
            let backend = match args.next().as_deref().and_then(|s| s.to_str()) {
                Some("onnx") => Backend::Onnx,
                Some("torchscript") => Backend::TorchScript,
                Some("torch") => Backend::TorchExport,
                Some("darknet") => Backend::Darknet,
                _ => return Err("expected onnx, torch, torchscript or darknet".into()),
            };
            let profile = args.next().ok_or(usage)?;
            let (format, coco) = match profile.to_str().ok_or(usage)? {
                "v8" => (Export::Channels { classes: 80 }, true),
                s if s.starts_with("channels:") => (
                    Export::Channels {
                        classes: s[9..].parse()?,
                    },
                    false,
                ),
                "voc" => (Export::VocGrid, false),
                "maps" => (Export::V5Maps, true),
                "coco" => (Export::Rows { classes: 80 }, true),
                n => (
                    Export::Rows {
                        classes: n.parse()?,
                    },
                    false,
                ),
            };
            let side = args.next().ok_or(usage)?.to_str().ok_or(usage)?.parse()?;
            let path = args.next().ok_or(usage)?;
            let python = std::env::var_os("PLIMZI_PYTHON").unwrap_or_else(|| "python3".into());
            let pad = if backend == Backend::Darknet {
                128
            } else {
                114
            };
            (
                Detector::External(Session::open(
                    python,
                    backend,
                    path,
                    format,
                    [side, side],
                    pad,
                )?),
                coco,
            )
        }
    } else {
        let mut weights = Vec::new();
        File::open(path)?
            .take(Tiny::MAX_BYTES as u64 + 1)
            .read_to_end(&mut weights)?;
        (Detector::Native(Tiny::from_darknet(&weights)?), true)
    };
    if args.len() == 0 {
        return Err(usage.into());
    }
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 48 << 20,
    };
    let mut out = io::stdout().lock();
    writeln!(out, "image,class,score,left,top,right,bottom,name,track")?;
    for (index, path) in args.enumerate() {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(limits.input_bytes as u64 + 1)
            .read_to_end(&mut bytes)?;
        let image = decode(&bytes, limits)?;
        let size = (image.view().width(), image.view().height());
        let min_score = if recover { 0.1 } else { 0.25 };
        let detections = match &mut model {
            #[cfg(all(feature = "ort", not(target_arch = "wasm32")))]
            Detector::Ort(net) => net.detect(image.view(), min_score, 0.45)?,
            Detector::Native(net) => net.detect(image.view(), min_score, 0.45)?,
            #[cfg(not(target_arch = "wasm32"))]
            Detector::External(net) => net.detect(image.view(), min_score, 0.45)?,
        };
        let ids = if let Some(t) = &mut tracker {
            if previous.replace(size).is_some_and(|s| s != size) {
                return Err("tracking requires equal frame sizes".into());
            }
            if recover {
                t.update_scored(&detections, 0.25, 0.2)?
            } else {
                t.update(&detections)?
            }
        } else {
            Vec::new()
        };
        for (i, b) in detections.iter().enumerate() {
            if ids.get(i) == Some(&0) {
                continue;
            }
            let [l, t, r, d] = b.bounds;
            let name = if coco {
                TinyV3::class_name(b.class).ok_or("unknown COCO class")?
            } else {
                ""
            };
            let id = ids.get(i).map(u64::to_string).unwrap_or_default();
            writeln!(
                out,
                "{index},{},{},{l},{t},{r},{d},{name},{id}",
                b.class, b.score
            )?;
        }
    }
    Ok(())
}
