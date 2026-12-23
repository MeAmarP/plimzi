//! Run the fixed COCO model on local photographs, loading weights once.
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

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "expected [--track] yolo-tiny.weights and at least one local image";
    let first = args.next().ok_or(usage)?;
    let (path, mut tracker) = if first == "--track" {
        (args.next().ok_or(usage)?, Some(MultiTracker::new(0.25, 2)?))
    } else {
        (first, None)
    };
    let mut previous = None;
    if args.len() == 0 {
        return Err(usage.into());
    }
    let mut weights = Vec::new();
    File::open(path)?
        .take(Tiny::MAX_BYTES as u64 + 1)
        .read_to_end(&mut weights)?;
    let model = Tiny::from_darknet(&weights)?;
    drop(weights);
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
        let detections = model.detect(image.view(), 0.25, 0.45)?;
        let ids = if let Some(t) = &mut tracker {
            if previous.replace(size).is_some_and(|s| s != size) {
                return Err("tracking requires equal frame sizes".into());
            }
            t.update(&detections)?
        } else {
            Vec::new()
        };
        for (i, b) in detections.iter().enumerate() {
            let [l, t, r, d] = b.bounds;
            let name = TinyV3::class_name(b.class).ok_or("unknown COCO class")?;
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
