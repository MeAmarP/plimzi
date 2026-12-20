use plimzi::{
    core::{Image, ImageError, PixelFormat},
    gapi::{Graph, Op},
    imgproc::{box_blur_3x3, grayscale, resize_nearest},
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), ImageError> {
    for (w, h) in [(640, 480), (1280, 720), (1920, 1080)] {
        let mut input = Image::zeros(w, h, PixelFormat::Rgb8)?;
        for (i, v) in input.as_bytes_mut().iter_mut().enumerate() {
            *v = (i * 31) as u8;
        }
        let frame = input.view();
        let mut graph = Graph::compile(
            frame.into(),
            &[
                (0, Op::Gray),
                (1, Op::Blur),
                (
                    2,
                    Op::Resize {
                        width: w / 2,
                        height: h / 2,
                    },
                ),
            ],
        )?;
        let gray = grayscale(frame)?;
        let blurred = box_blur_3x3(gray.view())?;
        let expected = resize_nearest(blurred.view(), w / 2, h / 2)?;
        let result = graph.run(frame)?.get(3).unwrap();
        for y in 0..h / 2 {
            assert_eq!(result.row(y), expected.view().row(y));
        }
        drop((gray, blurred, expected));
        for _ in 0..5 {
            black_box(graph.run(black_box(frame))?);
        }
        let mut times = [0.; 31];
        for sample in &mut times {
            let start = Instant::now();
            black_box(graph.run(black_box(frame))?);
            *sample = start.elapsed().as_secs_f64();
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{w}x{h} median {:.3} ms, p95 {:.3} ms, {:.2} MP/s",
            times[15] * 1000.,
            times[29] * 1000.,
            (w * h) as f64 / times[15] / 1e6
        );
    }
    Ok(())
}
