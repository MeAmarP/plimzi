use plimzi::{
    imgcodecs::{DecodeLimits, decode},
    imgproc::{
        Connectivity, connected_components, dilate_3x3, erode_3x3, grayscale, otsu_threshold,
        threshold,
    },
};
use std::{error::Error, fs::File, io::Read};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected input image")?;
    let limits = DecodeLimits {
        input_bytes: 32 << 20,
        raster_bytes: 16 << 20,
    };
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limits.input_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let image = decode(&bytes, limits)?;
    let gray = grayscale(image.view())?;
    let cutoff = otsu_threshold(gray.view())?;
    let mask = threshold(gray.view(), cutoff)?;
    let opened = dilate_3x3(erode_3x3(mask.view())?.view())?;
    let objects = connected_components(opened.view(), Connectivity::Eight)?;
    println!("cutoff {cutoff}, {} regions", objects.regions.len());
    if let Some(largest) = objects.regions.iter().max_by_key(|r| r.area) {
        println!("largest {largest:?}");
    }
    Ok(())
}
