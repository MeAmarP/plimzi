//! Save YOLOv8n-seg instance masks and combined class maps for local files.
#[cfg(target_arch = "wasm32")]
fn main() {
    eprintln!("external workers need a native platform");
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plimzi::{
        imgcodecs::{CodecError, DecodeLimits, decode, decode16, encode_netpbm},
        imgproc::color16::Color16,
        objdetect::yolo::{
            Export,
            runtime::{Backend, Session},
        },
    };
    use std::{
        fs::{self, File},
        io::{self, Read, Write},
        path::PathBuf,
    };

    let mut args = std::env::args_os().skip(1);
    let usage = "expected MODEL.onnx NEW_OUTPUT_DIR IMAGE...";
    let model = args.next().ok_or(usage)?;
    let dir = PathBuf::from(args.next().ok_or(usage)?);
    if args.len() == 0 {
        return Err(usage.into());
    }
    let python = std::env::var_os("PLIMZI_PYTHON").unwrap_or_else(|| "python3".into());
    let mut session = Session::open(
        python,
        Backend::Onnx,
        model,
        Export::Segmentation { classes: 80 },
        [640, 640],
        114,
    )?;
    fs::create_dir(&dir)?;
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 48 << 20,
    };
    let mut out = io::stdout().lock();
    writeln!(out, "image,instance,class,score,left,top,right,bottom")?;
    for (i, path) in args.enumerate() {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(limits.input_bytes as u64 + 1)
            .read_to_end(&mut bytes)?;
        let image = match decode16(&bytes, limits) {
            Ok(frame) => {
                let w = frame.width as usize;
                let c = usize::from(frame.channels);
                Color16::new(&frame.samples, w, frame.height as usize, c, w * c)?.to_rgb8()?
            }
            Err(CodecError::UnsupportedFormat) => decode(&bytes, limits)?,
            Err(err) => return Err(err.into()),
        };
        let result = session.segment(image.view(), 0.25, 0.45, 128 << 20)?;
        encode_netpbm(
            result.semantic()?.view(),
            File::create_new(dir.join(format!("{i}.pgm")))?,
        )?;
        for (j, obj) in result.objects().iter().enumerate() {
            encode_netpbm(
                obj.mask.view(),
                File::create_new(dir.join(format!("{i}-{j}.pgm")))?,
            )?;
            let b = &obj.detection;
            let [l, t, r, d] = b.bounds;
            writeln!(out, "{i},{j},{},{},{l},{t},{r},{d}", b.class, b.score)?;
        }
    }
    Ok(())
}
