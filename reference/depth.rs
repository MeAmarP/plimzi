//! Static consistency check on consecutive OpenCV extra DynaFu depth frames.
use plimzi::{
    geometry::{Camera, Pose},
    imgcodecs::{DecodeLimits, decode16},
    ptcloud::{Point, registration::icp},
};
use std::{error::Error, fs, path::Path};

fn sample(path: &Path) -> Result<Vec<Point>, Box<dyn Error>> {
    let frame = decode16(
        &fs::read(path)?,
        DecodeLimits {
            input_bytes: 1 << 20,
            raster_bytes: 1 << 20,
        },
    )?;
    assert_eq!((frame.width, frame.height, frame.channels), (640, 480, 1));
    // Same pinhole assumptions as the pinned KinFu default parameters.
    let camera = Camera {
        fx: 525.,
        fy: 525.,
        cx: 319.5,
        cy: 239.5,
    };
    let mut cloud = Vec::new();
    for y in (8..480).step_by(24) {
        for x in (8..640).step_by(24) {
            let z = f64::from(frame.samples[y * 640 + x]) / 5000.;
            if let Some(p) = camera.unproject([x as f64, y as f64], z) {
                cloud.push(p);
            }
        }
    }
    Ok(cloud)
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .ok_or("expected DynaFu depth directory")?;
    let mut paths = fs::read_dir(directory)?
        .map(|f| f.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.retain(|p| p.extension().is_some_and(|ext| ext == "png"));
    paths.sort();
    assert!(paths.len() >= 5);
    let initial = Pose {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        translation: [0.; 3],
    };
    let mut source = sample(&paths[0])?;
    for path in &paths[1..5] {
        let target = sample(path)?;
        let fit = icp(&source, &target, initial, 0.05, 8).ok_or("registration failed")?;
        let fraction = fit.pairs as f64 / source.len() as f64;
        println!(
            "{} pairs, {:.2}% accepted, {:.3} mm RMS",
            fit.pairs,
            100. * fraction,
            1000. * fit.rms
        );
        assert!(fit.pose.is_rigid() && fraction > 0.9 && fit.rms < 0.015);
        source = target;
    }
    Ok(())
}
