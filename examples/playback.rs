use plimzi::{
    imgproc::resize_nearest,
    video::{FrameSource, y4m},
};
use std::{
    error::Error,
    io::{self, IsTerminal, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut source = y4m::Reader::new(io::stdin().lock(), 32 << 20)?;
    let mut out = io::stdout().lock();
    let interactive = out.is_terminal();
    let start = Instant::now();
    let mut count = 0;
    if interactive {
        write!(out, "\x1b[2J")?;
    }
    while let Some(frame) = source.next_frame()? {
        count += 1;
        if interactive {
            let small = resize_nearest(frame.image.view(), 64, 24)?;
            std::thread::sleep(frame.timestamp.saturating_sub(start.elapsed()));
            write!(out, "\x1b[H")?;
            for row in small.as_bytes().chunks_exact(64) {
                for &v in row {
                    out.write_all(&[b" .:-=+*#%@"[usize::from(v) * 10 / 256]])?;
                }
                writeln!(out)?;
            }
            out.flush()?;
        } else {
            writeln!(out, "{count} {}", frame.timestamp.as_nanos())?;
        }
    }
    Ok(())
}
