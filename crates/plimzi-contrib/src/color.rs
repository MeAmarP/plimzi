use plimzi_core::{Image, ImageError, ImageView, PixelFormat, numeric::Matrix};

/// Three affine RGB rows fitted in sample space. Use chart readings and
/// targets in the same transfer function. No gamma or profile conversion.
#[derive(Clone, Copy, Debug)]
pub struct ColorCorrection([[f64; 4]; 3]);

impl ColorCorrection {
    /// Least-squares fit of measured and target swatches. At least four
    /// affinely independent measured colors are required.
    pub fn fit(patches: &[([u8; 3], [u8; 3])]) -> Result<Self, ImageError> {
        if patches.len() < 4 {
            return Err(ImageError::InvalidParameter);
        }
        let mut normal = [[0.; 4]; 4];
        let mut rhs = [[0.; 4]; 3];
        for &(sample, target) in patches {
            let [r, g, b] = sample.map(f64::from);
            let v = [r, g, b, 1.];
            for i in 0..4 {
                for j in 0..4 {
                    normal[i][j] += v[i] * v[j];
                }
                for c in 0..3 {
                    rhs[c][i] += v[i] * f64::from(target[c]);
                }
            }
        }
        let mut rows = [[0.; 4]; 3];
        for (row, b) in rows.iter_mut().zip(rhs) {
            *row = Matrix(normal)
                .solve(b)
                .ok_or(ImageError::InvalidParameter)?;
        }
        Ok(Self(rows))
    }

    /// Rounds to nearest, saturates to `[0, 255]` and preserves straight alpha.
    pub fn apply(&self, input: ImageView<'_>) -> Result<Image, ImageError> {
        if input.format() == PixelFormat::Gray8 {
            return Err(ImageError::UnsupportedFormat);
        }
        let mut out = Image::zeros(input.width(), input.height(), input.format())?;
        out.view_mut().copy_from(input)?;
        for p in out
            .as_bytes_mut()
            .chunks_exact_mut(input.format().channels())
        {
            let (r, g, b) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            for (v, [a, d, e, offset]) in p.iter_mut().zip(self.0) {
                *v = (a * r + d * g + e * b + offset).round().clamp(0., 255.) as u8;
            }
        }
        Ok(out)
    }
}

#[test]
fn corrects_held_out_color_and_rejects_a_gray_chart() {
    let patches = [
        ([0, 0, 0], [5, 0, 0]),
        ([100, 0, 0], [5, 0, 100]),
        ([0, 100, 0], [5, 200, 0]),
        ([0, 0, 100], [105, 0, 0]),
        ([100, 100, 100], [105, 200, 100]),
    ];
    let model = ColorCorrection::fit(&patches).unwrap();
    let view = ImageView::from_bytes(
        1,
        2,
        PixelFormat::Rgba8,
        5,
        &[25, 40, 50, 60, 1, 0, 200, 254, 42],
    )
    .unwrap();
    assert_eq!(
        model.apply(view).unwrap().as_bytes(),
        [55, 80, 25, 60, 255, 255, 0, 42]
    );
    assert!(ColorCorrection::fit(&[patches[4]; 6]).is_err());
}
