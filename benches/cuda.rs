#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plimzi::{
        core::{Image, PixelFormat},
        cuda::Cuda,
        imgproc::{backend::GrayscaleBackend, grayscale},
    };
    use std::{hint::black_box, time::Instant};
    let gpu = Cuda::new(0)?;
    let mut image = Image::zeros(1920, 1080, PixelFormat::Rgb8)?;
    for (i, b) in image.as_bytes_mut().iter_mut().enumerate() {
        *b = (i * 31) as u8;
    }
    let view = image.view();
    let reference = grayscale(view)?;
    assert_eq!(gpu.convert(view)?, reference);
    println!("{} {:?}", gpu.device(), gpu.transfer(view));
    for _ in 0..5 {
        black_box(gpu.convert(black_box(view))?);
    }
    let mut ms = [0.; 31];
    for sample in &mut ms {
        let start = Instant::now();
        black_box(gpu.convert(black_box(view))?);
        *sample = start.elapsed().as_secs_f64() * 1000.;
    }
    ms.sort_by(f64::total_cmp);
    println!("median {:.3} ms, p95 {:.3} ms", ms[15], ms[29]);
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("CUDA benchmark requires x86-64 Linux");
}
