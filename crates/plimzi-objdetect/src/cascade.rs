//! Multi-scale detection using OpenCV-format local binary pattern cascades.
use crate::{Detection, suppress};
use plimzi_core::{ImageError, ImageView, PixelFormat};
use plimzi_imgproc::resize_area;
use roxmltree::{Document, Node, ParsingOptions};

struct Stump {
    cell: [usize; 4],
    subset: [u32; 8],
    leaves: [f32; 2],
}

struct Stage {
    threshold: f32,
    stumps: Vec<Stump>,
}

/// A boosted cascade of single-split categorical classifiers.
pub struct LbpCascade {
    window: [usize; 2],
    stages: Vec<Stage>,
}

fn child<'a, 'b>(p: Node<'a, 'b>, name: &str) -> Option<Node<'a, 'b>> {
    let mut nodes = p.children().filter(|n| n.has_tag_name(name));
    let one = nodes.next()?;
    nodes.next().is_none().then_some(one)
}

fn values<T: std::str::FromStr, const N: usize>(node: Node<'_, '_>, name: &str) -> Option<[T; N]> {
    let mut tokens = child(node, name)?.text()?.split_whitespace();
    let v = tokens
        .by_ref()
        .take(N)
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if tokens.next().is_some() {
        return None;
    }
    v.try_into().ok()
}

fn items<'a, 'b>(node: Node<'a, 'b>, name: &str) -> Option<Vec<Node<'a, 'b>>> {
    let nodes: Vec<_> = child(node, name)?
        .children()
        .filter(Node::is_element)
        .collect();
    (!nodes.is_empty() && nodes.iter().all(|n| n.has_tag_name("_"))).then_some(nodes)
}

impl LbpCascade {
    /// Parse a trusted BOOST/LBP XML cascade with 256 categories and
    /// decision stumps. Reject unsupported or malformed models, XML above
    /// 2 MiB, more than 100,000 XML nodes and windows larger than 4096².
    pub fn from_xml(xml: &str) -> Result<Self, ImageError> {
        Self::parse(xml).ok_or(ImageError::InvalidParameter)
    }

    fn parse(xml: &str) -> Option<Self> {
        if xml.len() > 2 << 20 {
            return None;
        }
        let doc = Document::parse_with_options(
            xml,
            ParsingOptions {
                allow_dtd: false,
                nodes_limit: 100_000,
            },
        )
        .ok()?;
        let root = doc.root_element();
        if !root.has_tag_name("opencv_storage") {
            return None;
        }
        let c = child(root, "cascade")?;
        if child(c, "stageType")?.text()?.trim() != "BOOST"
            || child(c, "featureType")?.text()?.trim() != "LBP"
            || values::<usize, 1>(child(c, "featureParams")?, "maxCatCount")? != [256]
        {
            return None;
        }
        let [width] = values::<usize, 1>(c, "width")?;
        let [height] = values::<usize, 1>(c, "height")?;
        if !(3..=4096).contains(&width) || !(3..=4096).contains(&height) {
            return None;
        }
        let mut features = Vec::new();
        for f in items(c, "features")? {
            let [x, y, w, h] = values::<usize, 4>(f, "rect")?;
            if w == 0 || h == 0 || w > width.checked_sub(x)? / 3 || h > height.checked_sub(y)? / 3 {
                return None;
            }
            features.push([x, y, w, h]);
        }
        let mut stages = Vec::new();
        for s in items(c, "stages")? {
            let [threshold] = values::<f32, 1>(s, "stageThreshold")?;
            if !threshold.is_finite() {
                return None;
            }
            let mut stumps = Vec::new();
            for t in items(s, "weakClassifiers")? {
                let nodes = values::<i32, 11>(t, "internalNodes")?;
                let leaves = values::<f32, 2>(t, "leafValues")?;
                if nodes[..2] != [0, -1] || !leaves.iter().all(|v| v.is_finite()) {
                    return None;
                }
                stumps.push(Stump {
                    cell: *features.get(usize::try_from(nodes[2]).ok()?)?,
                    subset: std::array::from_fn(|i| nodes[i + 3] as u32),
                    leaves,
                });
            }
            if values::<usize, 1>(s, "maxWeakCount")? != [stumps.len()] {
                return None;
            }
            stages.push(Stage { threshold, stumps });
        }
        if values::<usize, 1>(c, "stageNum")? != [stages.len()] {
            return None;
        }
        Some(Self {
            window: [width, height],
            stages,
        })
    }

    /// Search a Gray8 pyramid. Each level shrinks by `factor` (at least
    /// 1.05) and uses a positive stride in level pixels. Returns class 1
    /// detections scored by the number of overlapping positive windows.
    /// Average coordinates of windows with IoU at least 0.5 around each
    /// candidate, including itself. Require at least `min_votes` votes and
    /// suppress duplicate averages above 0.3 IoU. Bounds are in input pixels.
    /// Limits are 16 megapixels, 100 million stump evaluations and 4096
    /// positive windows before suppression.
    pub fn detect(
        &self,
        image: ImageView<'_>,
        factor: f64,
        stride: usize,
        min_votes: usize,
    ) -> Result<Vec<Detection>, ImageError> {
        if image.format() != PixelFormat::Gray8 {
            return Err(ImageError::UnsupportedFormat);
        }
        if !factor.is_finite()
            || factor < 1.05
            || stride == 0
            || min_votes == 0
            || image.width() * image.height() > 16_000_000
        {
            return Err(ImageError::InvalidParameter);
        }
        let [ww, wh] = self.window;
        let (mut w, mut h) = (image.width(), image.height());
        let mut budget = 100_000_000usize;
        let mut boxes = Vec::new();
        while w >= ww && h >= wh {
            let resized;
            let view = if w == image.width() {
                image
            } else {
                resized = resize_area(image, w, h)?;
                resized.view()
            };
            let integral = Integral::new(view)?;
            let sx = image.width() as f64 / w as f64;
            let sy = image.height() as f64 / h as f64;
            for y in (0..=h - wh).step_by(stride) {
                'window: for x in (0..=w - ww).step_by(stride) {
                    for stage in &self.stages {
                        budget = budget
                            .checked_sub(stage.stumps.len())
                            .ok_or(ImageError::InvalidParameter)?;
                        let mut sum = 0f64;
                        for stump in &stage.stumps {
                            let code = integral.code(x, y, stump.cell);
                            let inside = stump.subset[code / 32] & (1 << (code % 32)) != 0;
                            sum += f64::from(stump.leaves[usize::from(!inside)]);
                        }
                        if sum < f64::from(stage.threshold) {
                            continue 'window;
                        }
                    }
                    if boxes.len() >= 4096 {
                        return Err(ImageError::InvalidParameter);
                    }
                    boxes.push(Detection {
                        bounds: [
                            x as f64 * sx,
                            y as f64 * sy,
                            (x + ww) as f64 * sx,
                            (y + wh) as f64 * sy,
                        ]
                        .map(|v| v as f32),
                        class: 1,
                        score: 1.,
                    });
                }
            }
            w = (w as f64 / factor).floor() as usize;
            h = (h as f64 / factor).floor() as usize;
        }
        let mut consensus = Vec::new();
        for &seed in &boxes {
            let mut sums = [0f64; 4];
            let mut votes = 0;
            for &b in &boxes {
                if seed.iou(b) >= 0.5 {
                    for (sum, x) in sums.iter_mut().zip(b.bounds) {
                        *sum += f64::from(x);
                    }
                    votes += 1;
                }
            }
            if votes >= min_votes {
                consensus.push(Detection {
                    bounds: sums.map(|v| (v / votes as f64) as f32),
                    score: votes as f32,
                    ..seed
                });
            }
        }
        suppress(consensus, 0.3)
    }
}

// A zero border permits the same four lookups at every position.
// The 16 MP input bound keeps even an all-white prefix within u32.
struct Integral {
    sums: Vec<u32>,
    pitch: usize,
}

impl Integral {
    fn new(view: ImageView<'_>) -> Result<Self, ImageError> {
        let pitch = view.width() + 1;
        let len = pitch * (view.height() + 1);
        let mut sums = Vec::new();
        sums.try_reserve_exact(len)
            .map_err(|_| ImageError::AllocationFailed)?;
        sums.resize(len, 0);
        for y in 0..view.height() {
            let mut row = 0;
            for (x, &v) in view.row(y).unwrap().iter().enumerate() {
                row += u32::from(v);
                let i = (y + 1) * pitch + x + 1;
                sums[i] = sums[i - pitch] + row;
            }
        }
        Ok(Self { sums, pitch })
    }

    fn code(&self, x: usize, y: usize, [dx, dy, w, h]: [usize; 4]) -> usize {
        let origin = (y + dy) * self.pitch + x + dx;
        let step = self.pitch * h;
        let sum = |col: usize, row: usize| {
            let a = origin + col * w + row * step;
            let b = a + step;
            (self.sums[b + w] - self.sums[b]) - (self.sums[a + w] - self.sums[a])
        };
        let center = sum(1, 1);
        // Clockwise from top left, most significant bit first.
        [
            (0, 0),
            (1, 0),
            (2, 0),
            (2, 1),
            (2, 2),
            (1, 2),
            (0, 2),
            (0, 1),
        ]
        .into_iter()
        .fold(0, |bits, (i, j)| {
            (bits << 1) | usize::from(sum(i, j) >= center)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The top left neighbor alone must be at least as bright as the center.
    // Binary code 10000000 selects bit zero in word four of the subset.
    const XML: &str = r#"<opencv_storage><cascade>
    <stageType>BOOST</stageType><featureType>LBP</featureType>
    <width>3</width><height>3</height>
    <featureParams><maxCatCount>256</maxCatCount></featureParams>
    <stageNum>1</stageNum><stages><_><maxWeakCount>1</maxWeakCount>
    <stageThreshold>0</stageThreshold><weakClassifiers><_>
    <internalNodes>0 -1 0 0 0 0 0 1 0 0 0</internalNodes>
    <leafValues>1 -1</leafValues></_></weakClassifiers></_></stages>
    <features><_><rect>0 0 1 1</rect></_></features>
    </cascade></opencv_storage>"#;

    #[test]
    fn compares_block_sums_in_padded_input_and_requires_consensus() {
        let cascade = LbpCascade::from_xml(XML).unwrap();
        let image = ImageView::from_bytes(
            4,
            3,
            PixelFormat::Gray8,
            5,
            &[0, 9, 0, 0, 255, 0, 0, 9, 0, 255, 0, 0, 0, 0],
        )
        .unwrap();
        let boxes = cascade.detect(image, 1.2, 1, 1).unwrap();
        assert_eq!(
            boxes,
            [Detection {
                bounds: [1., 0., 4., 3.],
                class: 1,
                score: 1.
            }]
        );
        assert!(cascade.detect(image, 1.2, 1, 2).unwrap().is_empty());
        for (factor, step, votes) in [(1., 1, 1), (f64::NAN, 1, 1), (1.1, 0, 1), (1.1, 1, 0)] {
            assert!(cascade.detect(image, factor, step, votes).is_err());
        }
    }

    #[test]
    fn averages_overlapping_windows_and_accepts_signed_masks() {
        let xml = XML.replace("0 -1 0 0 0 0 0 1 0 0 0", "0 -1 0 0 0 0 0 0 0 0 -2147483648");
        let cascade = LbpCascade::from_xml(&xml).unwrap();
        let white = ImageView::from_bytes(4, 3, PixelFormat::Gray8, 4, &[255; 12]).unwrap();
        assert_eq!(
            cascade.detect(white, 1.2, 1, 2).unwrap(),
            [Detection {
                bounds: [0.5, 0., 3.5, 3.],
                class: 1,
                score: 2.
            }]
        );
    }

    #[test]
    fn rejects_bad_feature_indices_dimensions_and_trees() {
        for (from, to) in [
            ("LBP", "HAAR"),
            ("0 -1 0", "0 -1 99"),
            ("0 -1 0", "0 2 0"),
            ("0 0 1 1", "0 0 2 1"),
            ("0 0 1 1", "0 0 0 1"),
            ("1 -1", "NaN -1"),
            ("<stageNum>1", "<stageNum>2"),
            ("<width>3", "<width>18446744073709551615"),
        ] {
            assert!(LbpCascade::from_xml(&XML.replace(from, to)).is_err());
        }
        assert!(LbpCascade::from_xml(&" ".repeat((2 << 20) + 1)).is_err());
        assert!(LbpCascade::from_xml(&XML[..XML.len() / 2]).is_err());
    }
}
