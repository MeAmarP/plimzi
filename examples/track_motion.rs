//! Track regions of change in a local file using the synthetic CPU network.
use plimzi::{
    dnn::Network,
    imgproc::{Connectivity, resize_bilinear},
    objdetect::{from_labels, tracking::MultiTracker},
    video::{FrameSource, ffmpeg::Source},
};
use std::{
    error::Error,
    io::{self, Write},
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "expected VIDEO [--background]";
    let path = args.next().ok_or(usage)?;
    let background = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(flag), None) if flag == "--background" => true,
        _ => return Err(usage.into()),
    };
    let model = std::fs::read("crates/plimzi-dnn/tests/data/motion.onnx")?;
    let net = Network::from_onnx(&model)?;
    let mut tracker = MultiTracker::new(0.15, 2)?;
    let mut source = Source::local(path, 4096 * 2160)?;
    let first = source.next_frame()?.ok_or("empty clip")?;
    let (width, height) = (first.image.view().width(), first.image.view().height());
    const W: usize = 160;
    const H: usize = 96;
    let mut input = vec![0f32; 2 * W * H];
    let small = resize_bilinear(first.image.view(), W, H)?;
    for (dst, &value) in input.iter_mut().zip(small.as_bytes()) {
        *dst = f32::from(value) / 255.;
    }
    let mut csv = io::BufWriter::new(io::stdout().lock());
    writeln!(
        csv,
        "frame,time_ns,track_id,left,top,right,bottom,mean_score"
    )?;
    let (mut frames, mut observations, mut tracks) = (1u64, 0u64, 0u64);
    while let Some(frame) = source.next_frame()? {
        let view = frame.image.view();
        if (view.width(), view.height()) != (width, height) {
            return Err("video changed size".into());
        }
        let small = resize_bilinear(view, W, H)?;
        for (dst, &value) in input[W * H..].iter_mut().zip(small.as_bytes()) {
            *dst = f32::from(value) / 255.;
        }
        let map = net.segment(&input, 0.75)?;
        // A 160 × 96 mask has room for at most 240 disjoint 64-pixel regions.
        let boxes = from_labels(map.labels.view(), &map.scores, Connectivity::Eight, 64)?;
        let ids = tracker.update(&boxes)?;
        for (b, id) in boxes.iter().zip(ids) {
            let [x, y, r, bottom] = b.bounds.map(|v| v as usize);
            let left = x * width / W;
            let top = y * height / H;
            let right = (r * width).div_ceil(W);
            let bottom = (bottom * height).div_ceil(H);
            writeln!(
                csv,
                "{frames},{},{id},{left},{top},{right},{bottom},{:.6}",
                frame.timestamp.as_nanos(),
                b.score
            )?;
            tracks = tracks.max(id);
            observations += 1;
        }
        frames += 1;
        if background {
            let (reference, current) = input.split_at_mut(W * H);
            for (mean, &sample) in reference.iter_mut().zip(current.iter()) {
                *mean += 0.1 * (sample - *mean);
            }
        } else {
            input.copy_within(W * H.., 0);
        }
    }
    csv.flush()?;
    eprintln!("{frames} frames, {observations} region observations, {tracks} track IDs");
    Ok(())
}
