//! Compare native operators against reference/pipeline.cpp outputs.
use plimzi::{
    imgcodecs::decode_netpbm,
    imgproc::{
        Derivative,
        basis::dct2,
        filter_2d,
        frequency::Spectrum,
        gaussian_blur, gradient, grayscale,
        intensity::{clahe, equalize},
        morphology::{Element, Operation},
        regions::distance_transform,
        resize_bilinear,
        spatial::{Order, laplacian, order_filter},
        threshold, warp_affine,
    },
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
    let cross = Element::disk(1)?;
    for (name, image, tolerance) in [
        ("filter2D", filter_2d(view, &[-1., 0., 1.], 3)?, 0),
        ("GaussianBlur", gaussian_blur(view, 1.)?, 1),
        ("resize", resize_bilinear(view, 11, 9)?, 1),
        (
            "warpAffine",
            warp_affine(view, 8, 6, [[1., 0., -0.5], [0., 1., 0.25]])?,
            1,
        ),
        ("equalizeHist", equalize(view)?, 1),
        ("clahe", clahe(view, [2, 2], 2.)?, 1),
        ("medianBlur", order_filter(view, 1, Order::Median)?, 0),
        ("open", cross.apply(view, Operation::Open)?, 0),
        ("close", cross.apply(view, Operation::Close)?, 0),
        ("gradient", cross.apply(view, Operation::Gradient)?, 0),
        ("top hat", cross.apply(view, Operation::WhiteTopHat)?, 0),
        ("black hat", cross.apply(view, Operation::BlackTopHat)?, 0),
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
    let mut cosine: Vec<_> = gray.as_bytes().iter().copied().map(f64::from).collect();
    dct2(&mut cosine, view.width(), false)?;
    let spectrum = Spectrum::forward(view)?;
    let numeric = fs::read(dir.join("numeric.bin"))?;
    let mut bytes = numeric.as_slice();
    for (name, samples, limit) in [
        (
            "laplacian",
            laplacian(view)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>(),
            0.,
        ),
        (
            "scharr dx",
            gradient(view, Derivative::Scharr)?
                .iter()
                .map(|g| f64::from(g.0))
                .collect(),
            0.,
        ),
        (
            "distance",
            distance_transform(threshold(view, 65)?.view())?,
            1e-6,
        ),
        ("dct", cosine, 1e-9),
        (
            "dft",
            spectrum
                .coefficients()
                .iter()
                .flat_map(|&(a, b)| [a, b])
                .collect(),
            1e-9,
        ),
    ] {
        let mut peak = 0f64;
        for actual in samples {
            let (value, rest) = bytes.split_at_checked(8).ok_or("short reference plane")?;
            bytes = rest;
            let error = (actual - f64::from_le_bytes(value.try_into()?)).abs();
            if !error.is_finite() || error > limit {
                return Err(format!("{name} error {error} exceeds {limit}").into());
            }
            peak = peak.max(error);
        }
        println!("{name} maximum absolute error {peak}");
    }
    if !bytes.is_empty() {
        return Err("trailing reference plane".into());
    }
    Ok(())
}
