use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Read, Write},
};

use plimzi::{
    imgcodecs::{decode_netpbm, encode_netpbm},
    imgproc::{box_blur_3x3, grayscale, resize_nearest},
};

const INPUT_LIMIT: usize = 32 * 1024 * 1024;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: cargo run --example pipeline -- <input.pnm> <output.pgm>".into());
    };

    let mut bytes = Vec::new();
    File::open(input)?
        .take(INPUT_LIMIT as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > INPUT_LIMIT {
        return Err("input is larger than 32 MiB".into());
    }

    let image = decode_netpbm(&bytes, INPUT_LIMIT)?;
    let gray = grayscale(image.view())?;
    let blurred = box_blur_3x3(gray.view())?;
    let view = blurred.view();
    let resized = resize_nearest(view, (view.width() / 2).max(1), (view.height() / 2).max(1))?;

    let mut writer = BufWriter::new(File::create(output)?);
    encode_netpbm(resized.view(), &mut writer)?;
    writer.flush()?;
    Ok(())
}
