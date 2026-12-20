use plimzi::{
    core::{Image, PixelFormat},
    imgproc::{
        backend::{self, Fallback, ThreadedCpu},
        grayscale,
    },
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut image = Image::zeros(1920, 1080, PixelFormat::Rgb8)?;
    for (i, v) in image.as_bytes_mut().iter_mut().enumerate() {
        *v = (i * 31) as u8;
    }
    let view = image.view();
    let reference = grayscale(view)?;
    println!(
        "available parallelism {}",
        std::thread::available_parallelism()?
    );
    for count in [1, 2, 4, 8] {
        let cpu = ThreadedCpu(count.try_into()?);
        let convert = || backend::grayscale(black_box(view), &cpu, Fallback::Never);
        assert_eq!(convert()?, reference);
        for _ in 0..5 {
            black_box(convert()?);
        }
        let mut samples = [0.; 31];
        for sample in &mut samples {
            let start = Instant::now();
            black_box(convert()?);
            *sample = start.elapsed().as_secs_f64() * 1000.;
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{count} workers, median {:.3} ms, p95 {:.3} ms",
            samples[15], samples[29]
        );
    }
    Ok(())
}
