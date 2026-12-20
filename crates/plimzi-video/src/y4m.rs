//! Streaming YUV4MPEG2 luma I/O. Reads progressive 8-bit mono, 4:2:0,
//! 4:2:2 and 4:4:4 frames without rescaling video-range luma. Writes mono.
use crate::{Frame, FrameSink, FrameSource};
use plimzi_core::{Image, PixelFormat};
use std::{
    io::{self, BufRead, Read, Write},
    time::Duration,
};

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid or unsupported Y4M stream",
    )
}

fn header(reader: &mut impl BufRead) -> io::Result<String> {
    let mut line = String::new();
    reader.take(4096).read_line(&mut line)?;
    if !line.ends_with('\n') || !line.is_ascii() {
        return Err(invalid());
    }
    Ok(line)
}
fn positive(value: &str) -> io::Result<u32> {
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| n != 0)
        .ok_or_else(invalid)
}

fn timestamp(index: u64, (num, den): (u32, u32)) -> io::Result<Duration> {
    let ticks = u128::from(index) * u128::from(den) * 1_000_000_000 / u128::from(num);
    let seconds = u64::try_from(ticks / 1_000_000_000).map_err(|_| invalid())?;
    Ok(Duration::new(seconds, (ticks % 1_000_000_000) as u32))
}

pub struct Reader<R> {
    reader: R,
    width: usize,
    height: usize,
    rate: (u32, u32),
    skip: usize,
    index: u64,
}

impl<R: BufRead> Reader<R> {
    /// Requires explicit dimensions and positive rational frame rate. The
    /// byte limit covers the packed luma output. Chroma is discarded in flight.
    pub fn new(mut reader: R, max_luma_bytes: usize) -> io::Result<Self> {
        let line = header(&mut reader)?;
        let mut tokens = line.split_ascii_whitespace();
        if tokens.next() != Some("YUV4MPEG2") {
            return Err(invalid());
        }
        let (mut w, mut h, mut rate) = (None, None, None);
        let mut color = "420jpeg";
        for token in tokens {
            let (key, value) = token.split_at(1);
            match key {
                "W" => w = Some(positive(value)? as usize),
                "H" => h = Some(positive(value)? as usize),
                "F" => {
                    let (a, b) = value.split_once(':').ok_or_else(invalid)?;
                    rate = Some((positive(a)?, positive(b)?));
                }
                "I" if value == "p" => {}
                "C" => color = value,
                "X" | "A" => {}
                _ => return Err(invalid()),
            }
        }
        let (width, height, rate) = (
            w.ok_or_else(invalid)?,
            h.ok_or_else(invalid)?,
            rate.ok_or_else(invalid)?,
        );
        let len = Image::byte_len(width, height, PixelFormat::Gray8).map_err(|_| invalid())?;
        if len > max_luma_bytes {
            return Err(invalid());
        }
        let skip = match color {
            "mono" => 0,
            "420" | "420jpeg" | "420mpeg2" | "420paldv" => {
                2 * width.div_ceil(2) * height.div_ceil(2)
            }
            "422" => 2 * width.div_ceil(2) * height,
            "444" => 2 * len,
            _ => return Err(invalid()),
        };
        Ok(Self {
            reader,
            width,
            height,
            rate,
            skip,
            index: 0,
        })
    }
}
impl<R: BufRead> FrameSource for Reader<R> {
    type Error = io::Error;
    fn next_frame(&mut self) -> io::Result<Option<Frame>> {
        if self.reader.fill_buf()?.is_empty() {
            return Ok(None);
        }
        if header(&mut self.reader)?.split_ascii_whitespace().next() != Some("FRAME") {
            return Err(invalid());
        }
        let mut image =
            Image::zeros(self.width, self.height, PixelFormat::Gray8).map_err(io::Error::other)?;
        self.reader.read_exact(image.as_bytes_mut())?;
        let skipped = io::copy(
            &mut self.reader.by_ref().take(self.skip as u64),
            &mut io::sink(),
        )?;
        if skipped != self.skip as u64 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let timestamp = timestamp(self.index, self.rate)?;
        self.index = self.index.checked_add(1).ok_or_else(invalid)?;
        Ok(Some(Frame { image, timestamp }))
    }
}

pub struct Writer<W> {
    writer: W,
    width: usize,
    height: usize,
    rate: (u32, u32),
    index: u64,
}
impl<W: Write> Writer<W> {
    pub fn new(mut writer: W, width: u32, height: u32, rate: (u32, u32)) -> io::Result<Self> {
        if width == 0 || height == 0 || rate.0 == 0 || rate.1 == 0 {
            return Err(invalid());
        }
        writeln!(
            writer,
            "YUV4MPEG2 W{width} H{height} F{}:{} Ip A1:1 Cmono",
            rate.0, rate.1
        )?;
        Ok(Self {
            writer,
            width: width as usize,
            height: height as usize,
            rate,
            index: 0,
        })
    }
    pub fn finish(mut self) -> io::Result<W> {
        self.writer.flush()?;
        Ok(self.writer)
    }
}
impl<W: Write> FrameSink for Writer<W> {
    type Error = io::Error;
    /// Timestamps must follow the constant frame rate starting at zero,
    /// truncated to nanoseconds.
    fn write_frame(&mut self, frame: &Frame) -> io::Result<()> {
        let v = frame.image.view();
        if (v.width(), v.height(), v.format()) != (self.width, self.height, PixelFormat::Gray8)
            || frame.timestamp != timestamp(self.index, self.rate)?
        {
            return Err(invalid());
        }
        let next = self.index.checked_add(1).ok_or_else(invalid)?;
        self.writer.write_all(b"FRAME\n")?;
        self.writer.write_all(frame.image.as_bytes())?;
        self.index = next;
        Ok(())
    }
}

#[test]
fn skips_chroma_and_preserves_frame_timing() {
    let stream = b"YUV4MPEG2 W2 H2 F30000:1001 Ip C420jpeg\nFRAME\n1234uvFRAME\n5678uv";
    let mut reader = Reader::new(&stream[..], 4).unwrap();
    let mut writer = Writer::new(Vec::new(), 2, 2, (30000, 1001)).unwrap();
    for _ in 0..2 {
        writer
            .write_frame(&reader.next_frame().unwrap().unwrap())
            .unwrap();
    }
    assert!(reader.next_frame().unwrap().is_none());
    let bytes = writer.finish().unwrap();
    let mut mono = Reader::new(&bytes[..], 4).unwrap();
    assert_eq!(
        mono.next_frame().unwrap().unwrap().image.as_bytes(),
        b"1234"
    );
    let frame = mono.next_frame().unwrap().unwrap();
    assert_eq!(frame.image.as_bytes(), b"5678");
    assert_eq!(frame.timestamp, Duration::from_nanos(33_366_666));
    assert!(Reader::new(&stream[..], 3).is_err());
    let mut truncated = Reader::new(&stream[..stream.len() - 1], 4).unwrap();
    truncated.next_frame().unwrap();
    assert!(truncated.next_frame().is_err());
    assert!(Reader::new(&[b'X'; 4097][..], 100).is_err());
}
