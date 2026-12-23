//! Measure a still and a local clip independently. All pixels stay in memory.
use plimzi::{
    core::{Image, PixelFormat},
    imgcodecs::{DecodeLimits, decode},
    imgproc::{grayscale, otsu_threshold},
    video::{Background, FrameSource, ffmpeg::Source},
};
use std::{error::Error, fs::File, io::Read, time::Duration};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "expected IMAGE VIDEO [--csv]";
    let still = args.next().ok_or(usage)?;
    let clip = args.next().ok_or(usage)?;
    let csv = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(flag), None) if flag == "--csv" => true,
        _ => return Err(usage.into()),
    };
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 64 << 20,
    };
    if !std::fs::metadata(&still)?.is_file() {
        return Err("expected a regular image file".into());
    }
    let mut data = Vec::new();
    File::open(still)?
        .take(limits.input_bytes as u64 + 1)
        .read_to_end(&mut data)?;
    let gray = grayscale(decode(&data, limits)?.view())?;
    let still_shape = (gray.view().width(), gray.view().height());
    let threshold = otsu_threshold(gray.view())?;
    if !csv {
        println!(
            "Still {}×{}, Otsu threshold {threshold}",
            still_shape.0, still_shape.1
        );
    }

    let mut source = Source::local(clip, 4096 * 2160)?;
    let first = source.next_frame()?.ok_or("empty video")?;
    let shape = (first.image.view().width(), first.image.view().height());
    let mut background = Background::new(first.image.view())?;
    let mut mask = Image::zeros(shape.0, shape.1, PixelFormat::Gray8)?;
    let (mut count, mut last, mut peak) = (1u64, first.timestamp, 0.);
    if last != Duration::ZERO {
        return Err("expected stream to start at zero".into());
    }
    while let Some(frame) = source.next_frame()? {
        if frame.timestamp <= last {
            return Err("non-increasing timestamp".into());
        }
        let changed = background.apply_into(frame.image.view(), 0.05, 20, mask.view_mut())?;
        let fraction = changed as f64 / mask.as_bytes().len() as f64;
        peak = f64::max(peak, fraction);
        last = frame.timestamp;
        count += 1;
    }
    if csv {
        println!(
            "{},{},{threshold},{},{},{count},{},{peak:.8}",
            still_shape.0,
            still_shape.1,
            shape.0,
            shape.1,
            last.as_nanos()
        );
    } else {
        println!(
            "Video {}×{}, {count} frames, last timestamp {:.6} s, peak foreground {:.2}%",
            shape.0,
            shape.1,
            last.as_secs_f64(),
            100. * peak
        );
    }
    Ok(())
}
