use plimzi::{
    imgcodecs::{DecodeLimits, Format, decode, encode},
    imgproc::grayscale,
};
use std::{
    error::Error,
    fs::{self, File},
    io::Read,
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [src, dst] = args.as_slice() else {
        return Err("expected input file and output PNG path".into());
    };
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 128 << 20,
    };
    let mut bytes = Vec::new();
    File::open(src)?
        .take(limits.input_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let input = decode(&bytes, limits)?;
    let gray = grayscale(input.view())?;
    fs::write(dst, encode(gray.view(), Format::Png)?)?;
    Ok(())
}
