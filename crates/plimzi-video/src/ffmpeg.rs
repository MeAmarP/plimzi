//! Explicit FFmpeg process adapters. Uses the executable on PATH without
//! a shell. The caller owns the file handles. FFmpeg diagnostics go to stderr.
//! Use trusted streams and installations. FFmpeg maintains its own buffers.
use crate::{Frame, FrameSink, FrameSource, y4m};
use std::{
    fs::File,
    io::{self, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

/// Reaps the process even if a consumer exits early or header parsing fails.
struct Process(Child);
impl Process {
    fn finish(&mut self) -> io::Result<()> {
        let status = self.0.wait()?;
        if status.success() {
            Ok(())
        } else {
            Err(io::Error::other(format!("FFmpeg exited with {status}")))
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn command() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error"]);
    cmd
}

/// Reads progressive video luma. Frame timestamps start at zero and follow
/// the Y4M frame rate. Original presentation timestamps are discarded.
pub struct Source {
    frames: y4m::Reader<BufReader<ChildStdout>>,
    process: Process,
    ended: bool,
}
impl Source {
    /// Decodes an elementary H.264 stream on the CPU.
    pub fn h264(file: File, max_luma_bytes: usize) -> io::Result<Self> {
        let mut cmd = command();
        cmd.stdin(file).args(["-f", "h264", "-i", "pipe:0"]);
        Self::start(cmd, max_luma_bytes)
    }

    /// Requests H.264 hardware decoding via h264_cuvid. Requires NVDEC.
    pub fn nvdec(file: File, max_luma_bytes: usize) -> io::Result<Self> {
        let mut cmd = command();
        cmd.stdin(file)
            .args(["-f", "h264", "-c:v", "h264_cuvid", "-i", "pipe:0"]);
        Self::start(cmd, max_luma_bytes)
    }

    /// Opens /dev/videoN for capture. Only call for a user-selected device.
    #[cfg(target_os = "linux")]
    pub fn v4l2(index: u32, max_luma_bytes: usize) -> io::Result<Self> {
        let mut cmd = command();
        cmd.stdin(Stdio::null())
            .args(["-f", "v4l2", "-i"])
            .arg(format!("/dev/video{index}"));
        Self::start(cmd, max_luma_bytes)
    }
    fn start(mut cmd: Command, max_luma_bytes: usize) -> io::Result<Self> {
        if max_luma_bytes == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut process = Process(
            cmd.args(["-an", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "pipe:1"])
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let output = process
            .0
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("missing FFmpeg output"))?;
        let frames = y4m::Reader::new(BufReader::new(output), max_luma_bytes)?;
        Ok(Self {
            frames,
            process,
            ended: false,
        })
    }
}
impl FrameSource for Source {
    type Error = io::Error;
    fn next_frame(&mut self) -> io::Result<Option<Frame>> {
        if self.ended {
            return Ok(None);
        }
        let frame = self.frames.next_frame()?;
        if frame.is_none() {
            self.ended = true;
            self.process.finish()?;
        }
        Ok(frame)
    }
}

/// NVIDIA H.264 encoder accepting Gray8 frames with a constant frame rate.
/// Call [Self::finish] to flush delayed frames and check FFmpeg's exit status.
pub struct Nvenc {
    frames: y4m::Writer<ChildStdin>,
    process: Process,
}
impl Nvenc {
    /// Writes an elementary H.264 stream. Use a fresh writable file.
    pub fn new(file: File, width: u32, height: u32, rate: (u32, u32)) -> io::Result<Self> {
        if width == 0
            || height == 0
            || width % 2 != 0
            || height % 2 != 0
            || rate.0 == 0
            || rate.1 == 0
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut process = Process(
            command()
                .args([
                    "-f",
                    "yuv4mpegpipe",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "h264",
                    "pipe:1",
                ])
                .stdin(Stdio::piped())
                .stdout(file)
                .spawn()?,
        );
        let input = process
            .0
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("missing FFmpeg input"))?;
        Ok(Self {
            frames: y4m::Writer::new(input, width, height, rate)?,
            process,
        })
    }
    pub fn finish(mut self) -> io::Result<()> {
        drop(self.frames.finish()?);
        self.process.finish()
    }
}
impl FrameSink for Nvenc {
    type Error = io::Error;
    fn write_frame(&mut self, frame: &Frame) -> io::Result<()> {
        self.frames.write_frame(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plimzi_core::{Image, PixelFormat};
    use std::time::Duration;

    #[test]
    #[ignore = "requires FFmpeg with NVIDIA NVENC, CUVID and a compatible GPU"]
    fn hardware_round_trip_preserves_frame_order() -> io::Result<()> {
        let path = std::env::temp_dir().join(format!("plimzi-{}-test.h264", std::process::id()));
        let file = File::create_new(&path)?;
        let mut sink = Nvenc::new(file, 192, 128, (25, 1))?;
        let levels = [40u8, 90, 150, 210];
        for (i, &v) in levels.iter().enumerate() {
            let image = Image::from_vec(192, 128, PixelFormat::Gray8, vec![v; 192 * 128]).unwrap();
            sink.write_frame(&Frame {
                image,
                timestamp: Duration::from_millis(i as u64 * 40),
            })?;
        }
        sink.finish()?;
        let software = Source::h264(File::open(&path)?, 192 * 128)?;
        let hardware = Source::nvdec(File::open(&path)?, 192 * 128)?;
        for mut source in [software, hardware] {
            for (i, &v) in levels.iter().enumerate() {
                let frame = source.next_frame()?.unwrap();
                assert_eq!(frame.timestamp, Duration::from_millis(i as u64 * 40));
                assert_eq!(frame.image.as_bytes().len(), 192 * 128);
                let mean = plimzi_core::statistics(frame.image.view(), None)
                    .unwrap()
                    .unwrap()
                    .mean();
                assert!((mean - f64::from(v)).abs() < 16., "{mean} vs {v}");
            }
            assert!(source.next_frame()?.is_none());
            assert!(source.next_frame()?.is_none());
        }
        std::fs::remove_file(path)
    }
}
