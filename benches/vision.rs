//! Reproducible P1/P2 timings and known-transform feature quality.
use plimzi::{
    core::{Image, PixelFormat},
    features::{Index, Keypoint, mser, nearest, nearest_sift, orb, sift},
    geometry::{Camera, calibrate_world},
    imgcodecs::{DecodeLimits, Format, decode, encode},
    imgproc::{gaussian_blur, resize_bilinear},
};
use std::{hint::black_box, time::Instant};

fn measure<T>(name: &str, mut f: impl FnMut() -> T) {
    for _ in 0..5 {
        black_box(f());
    }
    let mut samples = [0.; 31];
    for t in &mut samples {
        let start = Instant::now();
        black_box(f());
        *t = start.elapsed().as_secs_f64() * 1000.;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{name}: median {:.5} ms, p95 {:.5} ms",
        samples[15], samples[29]
    );
}

fn quality<D>(name: &str, a: &[Keypoint<D>], b: &[Keypoint<D>], find: impl Fn(&D) -> usize) {
    let mut total = 0;
    let mut repeats = 0;
    let mut correct = 0;
    for p in a.iter().filter(|p| p.position[0] >= 8.) {
        let [x, y] = p.position;
        let matches = |q: &Keypoint<D>| (q.position[0] - x + 8.).hypot(q.position[1] - y) <= 1.;
        total += 1;
        repeats += usize::from(b.iter().any(matches));
        correct += usize::from(matches(&b[find(&p.descriptor)]));
    }
    assert!(total >= 5 && correct > 0);
    println!("{name}: {repeats}/{total} repeatable, {correct}/{total} correct nearest matches");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut image = Image::zeros(200, 160, PixelFormat::Gray8)?;
    let mut seed = 123456789u32;
    for v in image.as_bytes_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v = seed as u8;
    }
    let image = gaussian_blur(image.view(), 1.15)?;
    let a = image.view().crop(0, 0, 192, 160)?;
    let b = image.view().crop(8, 0, 192, 160)?;
    let png = encode(a, Format::Png)?;
    let limits = DecodeLimits {
        input_bytes: png.len(),
        raster_bytes: a.width() * a.height(),
    };
    let decoded = decode(&png, limits)?;
    for y in 0..a.height() {
        assert_eq!(decoded.view().row(y), a.row(y));
    }
    let binary = orb(a, 8, 3, 300)?;
    let other = orb(b, 8, 3, 300)?;
    let train: Vec<_> = other.iter().map(|p| p.descriptor).collect();
    let mut index = Index::default();
    let ids: Vec<_> = train.iter().map(|d| index.insert(*d)).collect();
    quality("ORB", &binary, &other, |d| nearest(d, &train).unwrap().0);
    for p in &binary {
        let (id, dist) = nearest(&p.descriptor, &train).unwrap();
        assert_eq!(index.nearest(&p.descriptor), Some((ids[id], dist)));
    }
    println!("BK-tree recall: {0}/{0}", binary.len());
    let floats = sift(a, 0.006, 3, 300)?;
    let other = sift(b, 0.006, 3, 300)?;
    let train: Vec<_> = other.iter().map(|p| p.descriptor).collect();
    quality("SIFT", &floats, &other, |d| {
        nearest_sift(d, &train).unwrap().0
    });
    let k = Camera {
        fx: 500.,
        fy: 510.,
        cx: 240.,
        cy: 170.,
    };
    let pairs: Vec<_> = (0..60)
        .map(|i| {
            let p = [
                (i % 5) as f64 - 2.,
                (i / 5 % 4) as f64 - 1.5,
                (i / 20) as f64 + 4.,
            ];
            (p, k.project(p).unwrap())
        })
        .collect();
    assert!(calibrate_world(&pairs).unwrap().rms_pixels < 1e-8);
    measure("PNG decode", || decode(black_box(&png), limits).unwrap());
    measure("Gaussian", || gaussian_blur(black_box(a), 1.).unwrap());
    measure("Bilinear", || {
        resize_bilinear(black_box(a), 96, 80).unwrap()
    });
    measure("ORB", || orb(black_box(a), 8, 3, 300).unwrap());
    measure("SIFT", || sift(black_box(a), 0.006, 3, 300).unwrap());
    measure("MSER", || mser(black_box(a), 5, 10, 300, 0.25).unwrap());
    measure("Calibration", || {
        calibrate_world(black_box(&pairs)).unwrap()
    });
    Ok(())
}
