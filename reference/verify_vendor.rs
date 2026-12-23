#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("Vendor checks require Linux");
    std::process::exit(1)
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plimzi::{
        core::{self, ImageView, PixelFormat},
        imgproc,
        vendor::{Operation, Provider},
    };
    use std::{path::PathBuf, time::Instant};
    let mut args = std::env::args().skip(1);
    let usage = "expected /absolute/worker cpu|fastcv|cann [device index]";
    let path = PathBuf::from(args.next().ok_or(usage)?);
    let provider = match args.next().as_deref() {
        Some("cpu") => Provider::CpuReference,
        Some("fastcv") => Provider::FastCv,
        Some("cann") => Provider::Cann(args.next().ok_or(usage)?.parse()?),
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let (w, h) = (640, 480);
    let pixels: Vec<_> = (0..(w + 9) * h)
        .map(|i| ((i * 17 + i / 23) % 256) as u8)
        .collect();
    let full = ImageView::from_bytes(w + 9, h, PixelFormat::Gray8, w + 9, &pixels)?;
    let a = full.crop(1, 0, w, h)?;
    let b = full.crop(4, 0, w, h)?;
    for (name, op) in [
        ("add", Operation::Add(b)),
        ("blur", Operation::Blur),
        ("half", Operation::Half),
    ] {
        if matches!(
            (provider, op),
            (Provider::FastCv, Operation::Add(_))
                | (Provider::Cann(_), Operation::Blur | Operation::Half)
        ) {
            continue;
        }
        let payload = provider.payload(a, op)?;
        let (expected, tolerance) = match op {
            Operation::Add(rhs) => (core::add(a, rhs)?, 0),
            Operation::Blur => (
                imgproc::filter_2d(a, &[1., 2., 1., 2., 4., 2., 1., 2., 1.].map(|v| v / 16.), 3)?,
                1,
            ),
            Operation::Half => (imgproc::resize_bilinear(a, w / 2, h / 2)?, 1),
        };
        let start = Instant::now();
        let result = provider.run(&path, a, op)?;
        let elapsed = start.elapsed();
        assert_eq!(result.as_bytes().len(), expected.as_bytes().len());
        let maximum = result
            .as_bytes()
            .iter()
            .zip(expected.as_bytes())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        println!("{provider:?} {name} {payload:?}, cold {elapsed:?}, max error {maximum}");
        assert!(maximum <= tolerance);
    }
    Ok(())
}
