//! Segment bright regions in a local photograph and write a binary mask.
use plimzi::{
    imgcodecs::{DecodeLimits, decode, encode_netpbm},
    imgproc::{
        grayscale,
        intensity::clahe,
        otsu_threshold,
        regions::chan_vese,
        shape::moments,
        spatial::{Order, order_filter},
        threshold,
    },
};
use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Read, Write},
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("expected a local input photograph and an output PGM path".into());
    };
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 16 << 20,
    };
    let mut bytes = Vec::new();
    File::open(input)?
        .take(limits.input_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let image = decode(&bytes, limits)?;
    let gray = grayscale(image.view())?;
    let clean = order_filter(gray.view(), 1, Order::Median)?;
    let grid = [clean.view().width().min(8), clean.view().height().min(8)];
    let enhanced = clahe(clean.view(), grid, 2.)?;
    let cutoff = otsu_threshold(enhanced.view())?;
    let seed = threshold(enhanced.view(), cutoff)?;
    let pixels = seed.as_bytes();
    if !pixels.contains(&0) || !pixels.contains(&255) {
        return Err("the image needs at least two intensity classes".into());
    }
    let mask = chan_vese(enhanced.view(), seed.view(), 600., 10)?;
    let shape = moments(mask.view())?.ok_or("empty foreground")?;
    let changed = pixels
        .iter()
        .zip(mask.as_bytes())
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "cutoff {cutoff}, {changed} labels changed, {} foreground pixels, centroid {:?}",
        shape.area, shape.centroid
    );
    let mut writer = BufWriter::new(File::create_new(output)?);
    encode_netpbm(mask.view(), &mut writer)?;
    writer.flush()?;
    Ok(())
}
