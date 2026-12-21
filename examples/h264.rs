//! Report average luma and generated timestamps for an elementary H.264 stream.
use plimzi::{
    core::statistics,
    video::{FrameSource, ffmpeg::Source},
};
use std::{env, fs::File, io};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let usage = || io::Error::new(io::ErrorKind::InvalidInput, "expected input.h264 [--nvdec]");
    let path = args.next().ok_or_else(usage)?;
    let decode = match (args.next(), args.next()) {
        (None, None) => Source::h264,
        (Some(flag), None) if flag == "--nvdec" => Source::nvdec,
        _ => return Err(usage().into()),
    };
    let mut source = decode(File::open(path)?, 4096 * 2160)?;
    while let Some(frame) = source.next_frame()? {
        if let Some(stats) = statistics(frame.image.view(), None)? {
            println!("{:?} mean luma {:.2}", frame.timestamp, stats.mean());
        }
    }
    Ok(())
}
