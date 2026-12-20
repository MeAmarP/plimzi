//! Compiled, reusable image graphs for fixed-shape frame streams.
#![forbid(unsafe_code)]
use plimzi_core::{Image, ImageError, ImageView, PixelFormat};
use plimzi_imgproc::{box_blur_3x3_into, grayscale_into, resize_nearest_into, threshold_into};

/// Every node reads a previous output. Index zero denotes the original frame.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Gray,
    Blur,
    Resize { width: usize, height: usize },
    Threshold(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub width: usize,
    pub height: usize,
    pub format: PixelFormat,
}

impl From<ImageView<'_>> for Shape {
    fn from(image: ImageView<'_>) -> Self {
        Self {
            width: image.width(),
            height: image.height(),
            format: image.format(),
        }
    }
}

/// A topologically ordered schedule. Each node has persistent output storage.
/// Running another frame invalidates borrowed outputs through exclusive access.
pub struct Graph {
    input: Shape,
    steps: Vec<(usize, Op, Image)>,
}

impl Graph {
    pub fn compile(input: Shape, ops: &[(usize, Op)]) -> Result<Self, ImageError> {
        Image::byte_len(input.width, input.height, input.format)?;
        if ops.is_empty() {
            return Err(ImageError::InvalidParameter);
        }
        let mut steps: Vec<(usize, Op, Image)> = Vec::new();
        for &(source, op) in ops {
            let mut shape = if source == 0 {
                input
            } else {
                Shape::from(
                    steps
                        .get(source - 1)
                        .ok_or(ImageError::OutOfBounds)?
                        .2
                        .view(),
                )
            };
            match op {
                Op::Gray => shape.format = PixelFormat::Gray8,
                Op::Resize { width, height } => {
                    shape.width = width;
                    shape.height = height;
                }
                Op::Threshold(_) if shape.format != PixelFormat::Gray8 => {
                    return Err(ImageError::UnsupportedFormat);
                }
                _ => {}
            }
            steps.push((
                source,
                op,
                Image::zeros(shape.width, shape.height, shape.format)?,
            ));
        }
        Ok(Self { input, steps })
    }
    /// Runs all nodes without allocating. Returns all intermediate and final outputs.
    pub fn run(&mut self, frame: ImageView<'_>) -> Result<Outputs<'_>, ImageError> {
        if Shape::from(frame) != self.input {
            return Err(ImageError::ShapeMismatch);
        }
        for i in 0..self.steps.len() {
            let (done, todo) = self.steps.split_at_mut(i);
            let (source, op, image) = &mut todo[0];
            let input = if *source == 0 {
                frame
            } else {
                done[*source - 1].2.view()
            };
            let dst = image.view_mut();
            match *op {
                Op::Gray => grayscale_into(input, dst)?,
                Op::Resize { .. } => resize_nearest_into(input, dst)?,
                Op::Blur => box_blur_3x3_into(input, dst)?,
                Op::Threshold(cutoff) => threshold_into(input, cutoff, dst)?,
            }
        }
        Ok(Outputs(&self.steps))
    }
}
pub struct Outputs<'a>(&'a [(usize, Op, Image)]);
impl<'a> Outputs<'a> {
    /// One-based output index matching the graph declaration.
    pub fn get(&self, id: usize) -> Option<ImageView<'a>> {
        self.0
            .get(id.checked_sub(1)?)
            .map(|(_, _, image)| image.view())
    }
}

#[test]
fn reuses_branched_outputs_across_frames() {
    let a = ImageView::from_bytes(2, 1, PixelFormat::Rgb8, 6, &[255, 0, 0, 0, 255, 0]).unwrap();
    let mut graph = Graph::compile(
        a.into(),
        &[
            (0, Op::Gray),
            (1, Op::Blur),
            (1, Op::Threshold(100)),
            (
                2,
                Op::Resize {
                    width: 1,
                    height: 1,
                },
            ),
        ],
    )
    .unwrap();
    let out = graph.run(a).unwrap();
    assert_eq!(out.get(3).unwrap().row(0).unwrap(), [0, 255]);
    let first = out.get(4).unwrap().row(0).unwrap();
    assert_eq!(first, [101]);
    let ptr = first.as_ptr();
    let b = Image::zeros(2, 1, PixelFormat::Rgb8).unwrap();
    let next = graph.run(b.view()).unwrap().get(4).unwrap().row(0).unwrap();
    assert_eq!(ptr, next.as_ptr());
    assert_eq!(next, [0]);
    assert!(Graph::compile(a.into(), &[(0, Op::Threshold(12))]).is_err());
    assert!(Graph::compile(a.into(), &[(1, Op::Blur)]).is_err());
    assert!(graph.run(a.crop(0, 0, 1, 1).unwrap()).is_err());
}
