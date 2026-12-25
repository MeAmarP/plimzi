//! Decode raw CPU predictions produced by reference/check_detectors.py.
use plimzi::objdetect::{rtdetr, ssd};
use std::{
    error::Error,
    io::{self, Read},
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [model, width, height] = args.as_slice() else {
        return Err("expected ssd300|rtdetr WIDTH HEIGHT".into());
    };
    let image: [usize; 2] = [width.parse()?, height.parse()?];
    if image.contains(&0) {
        return Err("empty image".into());
    }
    let (rows, classes) = match model.as_str() {
        "ssd300" => (8732, 91),
        "rtdetr" => (300, 80),
        _ => return Err("unknown model".into()),
    };
    let mut input = io::stdin().lock();
    let mut raw = vec![0u8; 4 * rows * (4 + classes)];
    input.read_exact(&mut raw)?;
    if input.read(&mut [0])? != 0 {
        return Err("unexpected trailing data".into());
    }
    let values: Vec<_> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let detections = if model == "ssd300" {
        let mut boxes = ssd::from_combined(
            &values,
            &ssd::AnchorSet::ssd300()?,
            classes,
            [0.1, 0.2],
            0.5,
            0.45,
        )?;
        for b in &mut boxes {
            for (i, v) in b.bounds.iter_mut().enumerate() {
                *v *= image[i % 2] as f32 / 300.;
            }
        }
        boxes
    } else {
        let (boxes, scores) = values.split_at(rows * 4);
        rtdetr::top_k(boxes, scores, image, classes, 0.5, rows)?
    };
    for b in detections {
        let [l, t, r, d] = b.bounds;
        println!("{},{},{l},{t},{r},{d}", b.class, b.score);
    }
    Ok(())
}
