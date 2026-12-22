//! Controlled noise on the pinned photograph, using only noisy pixels for guidance.
use plimzi::{
    contrib::{guided, regions::superpixels},
    core::{Image, PixelFormat},
    imgcodecs::{DecodeLimits, decode},
    imgproc::grayscale,
    photo::psnr,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected fruits.jpg")?;
    let image = decode(
        &std::fs::read(path)?,
        DecodeLimits {
            input_bytes: 1 << 20,
            raster_bytes: 2 << 20,
        },
    )?;
    let gray = grayscale(image.view())?;
    let reference = gray.view().crop(86, 57, 192, 128)?;
    let mut noisy = Image::zeros(192, 128, PixelFormat::Gray8)?;
    noisy.view_mut().copy_from(reference)?;
    let mut state = 71u32;
    for v in noisy.as_bytes_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = v.saturating_add_signed(((state >> 24) % 41) as i8 - 20);
    }
    let src = noisy.view();
    let base = psnr(reference, src)?;
    println!("Noisy input {base:.3} dB");
    for (name, filtered) in [
        ("guided", guided::filter(src, src, 2, 180.)?),
        (
            "joint bilateral",
            guided::joint_bilateral(src, src, 3, 2., 25.)?,
        ),
    ] {
        let quality = psnr(reference, filtered.view())?;
        println!("{name} {quality:.3} dB");
        assert!(quality > base + 1.);
    }
    let partition = superpixels(reference, 16, 30., 5)?;
    assert_eq!(partition.labels.len(), 192 * 128);
    let mut bins = vec![0usize; partition.count];
    for label in partition.labels {
        bins[label] += 1;
    }
    assert!(bins.iter().all(|&n| n > 0));
    println!("{} connected regions", partition.count);
    Ok(())
}
