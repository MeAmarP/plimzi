//! Run a trusted OpenCV LBP stump cascade on a local photograph.
use plimzi::{
    imgcodecs::{DecodeLimits, decode},
    imgproc::grayscale,
    objdetect::cascade::LbpCascade,
};
use std::{error::Error, fs::File, io::Read};

fn load(path: &std::ffi::OsStr, limit: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    if !std::fs::metadata(path)?.is_file() {
        return Err("expected a regular file".into());
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("file too large".into());
    }
    Ok(bytes)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [xml, photo] = args.as_slice() else {
        return Err("expected CASCADE.xml IMAGE".into());
    };
    let detector = LbpCascade::from_xml(std::str::from_utf8(&load(xml, 2 << 20)?)?)?;
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 64 << 20,
    };
    let gray = grayscale(decode(&load(photo, limits.input_bytes)?, limits)?.view())?;
    let boxes = detector.detect(gray.view(), 1.05, 1, 8)?;
    println!("left,top,right,bottom,votes");
    for b in boxes {
        let [l, t, r, bottom] = b.bounds;
        println!("{l:.2},{t:.2},{r:.2},{bottom:.2},{:.0}", b.score);
    }
    Ok(())
}
