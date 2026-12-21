use plimzi::{
    core::{Image, ImageView, PixelFormat},
    imgproc::{
        backend::{self, Fallback, GrayscaleBackend, ThreadedCpu},
        grayscale,
    },
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box, time::Instant};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn measure(
    label: &str,
    view: ImageView<'_>,
    reference: &Image,
    device: &dyn GrayscaleBackend,
    single_allocation: bool,
) -> Result<()> {
    let convert = || backend::grayscale(black_box(view), device, Fallback::Never);
    assert_eq!(&convert()?, reference);
    for _ in 0..5 {
        black_box(convert()?);
    }
    let mut samples = [0.; 31];
    let mut allocations = [0; 31];
    for (sample, alloc) in samples.iter_mut().zip(&mut allocations) {
        let region = Region::new(GLOBAL);
        let start = Instant::now();
        black_box(convert()?);
        *sample = start.elapsed().as_secs_f64() * 1000.;
        *alloc = region.change().allocations;
    }
    samples.sort_by(f64::total_cmp);
    allocations.sort_unstable();
    println!(
        "{label}, median {:.3} ms, p95 {:.3} ms, {:.1} MP/s, {} allocations, {:?}",
        samples[15],
        samples[29],
        (view.width() * view.height()) as f64 / samples[15] / 1000.,
        allocations[15],
        device.transfer(view)
    );
    if single_allocation {
        assert_eq!(allocations[15], 1, "expected one output allocation");
    }
    if view.width() == 1920 && std::env::var_os("PLIMZI_CHECK_1080P").is_some() {
        let budget = match device.transfer(view) {
            Some(backend::Transfer::Copy { .. }) => 10.0,
            _ if single_allocation => 4.0,
            _ => 2.0,
        };
        assert!(
            samples[15] <= budget,
            "{label} exceeded the {budget} ms median budget"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "available parallelism {}",
        std::thread::available_parallelism()?
    );
    for (w, h) in [(640, 480), (1920, 1080)] {
        println!("{w}x{h}");
        let mut image = Image::zeros(w, h, PixelFormat::Rgb8)?;
        for (i, v) in image.as_bytes_mut().iter_mut().enumerate() {
            *v = (i * 31) as u8;
        }
        let view = image.view();
        let reference = grayscale(view)?;
        for count in [1, 2, 4, 8] {
            measure(
                &format!("{count} worker(s)"),
                view,
                &reference,
                &ThreadedCpu(count.try_into()?),
                count == 1,
            )?;
        }
        #[cfg(feature = "simd")]
        measure("SIMD", view, &reference, &backend::Simd, true)?;
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        for name in plimzi::gpu::Gpu::devices() {
            let gpu = plimzi::gpu::Gpu::open(&name)?;
            measure(&name, view, &reference, &gpu, false)?;
        }
    }
    if let Ok(stats) = std::fs::read_to_string("/proc/self/status") {
        if let Some(peak) = stats.lines().find(|l| l.starts_with("VmHWM:")) {
            println!("{peak}");
        }
    }
    Ok(())
}
