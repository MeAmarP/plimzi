//! Rebuild the small valid corpus from synthetic samples in this checkout.
use plimzi::{
    core::{Image, PixelFormat, numeric::Tensor, storage},
    imgcodecs::{self, Format, Image16},
};
use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("corpus/readers");
    fs::create_dir_all(&dir)?;
    let img = Image::from_vec(2, 1, PixelFormat::Rgb8, vec![255, 0, 0, 0, 255, 0])?;
    for kind in [
        Format::Png,
        Format::Jpeg,
        Format::Gif,
        Format::Tiff,
        Format::WebP,
    ] {
        fs::write(
            dir.join(format!("rgb.{kind:?}")),
            imgcodecs::encode(img.view(), kind)?,
        )?;
    }
    let deep = Image16 {
        width: 2,
        height: 1,
        channels: 1,
        samples: vec![257, 65535],
    };
    for kind in [Format::Png, Format::Tiff] {
        fs::write(
            dir.join(format!("gray16.{kind:?}")),
            imgcodecs::encode16(&deep, kind)?,
        )?;
    }
    for (name, format) in [
        ("gray.pgm", PixelFormat::Gray8),
        ("rgb.ppm", PixelFormat::Rgb8),
    ] {
        let mut file = fs::File::create(dir.join(name))?;
        imgcodecs::encode_netpbm(Image::zeros(2, 1, format)?.view(), &mut file)?;
    }
    fs::write(
        dir.join("tensor.plz"),
        storage::encode_tensor(&Tensor::new(vec![2], vec![1., 2.])?)?,
    )?;
    fs::write(dir.join("image.plz"), storage::encode_image(img.view())?)?;
    Ok(())
}
