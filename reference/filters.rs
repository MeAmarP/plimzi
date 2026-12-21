//! Compare native operators against reference/pipeline.cpp outputs.
use plimzi::{
    imgcodecs::decode_netpbm,
    imgproc::{filter_2d, gaussian_blur, grayscale, resize_bilinear, warp_affine},
};
use std::{error::Error, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected reference directory")?,
    );
    let input = decode_netpbm(&fs::read(dir.join("input.ppm"))?, 144)?;
    let gray = grayscale(input.view())?;
    let view = gray.view();
    let expected = fs::read(dir.join("filters.bin"))?;
    let mut remaining = expected.as_slice();
    for (name, image, tolerance) in [
        ("filter2D", filter_2d(view, &[-1., 0., 1.], 3)?, 0),
        ("GaussianBlur", gaussian_blur(view, 1.)?, 1),
        ("resize", resize_bilinear(view, 11, 9)?, 1),
        (
            "warpAffine",
            warp_affine(view, 8, 6, [[1., 0., -0.5], [0., 1., 0.25]])?,
            1,
        ),
    ] {
        let actual = image.as_bytes();
        let (values, rest) = remaining
            .split_at_checked(actual.len())
            .ok_or("short reference output")?;
        let peak = values
            .iter()
            .zip(actual)
            .map(|(&x, &y)| x.abs_diff(y))
            .max()
            .ok_or("empty comparison")?;
        println!("{name} maximum absolute error {peak}");
        if peak > tolerance {
            return Err(format!("{name} exceeds tolerance {tolerance}").into());
        }
        remaining = rest;
    }
    if !remaining.is_empty() {
        return Err("trailing reference output".into());
    }
    Ok(())
}
