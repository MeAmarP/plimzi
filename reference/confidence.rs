//! Exhaustive, deterministic confidence measurements on a synthetic 2×4 fixture.
use plimzi::dnn::{ModelError, Network};

#[derive(Debug)]
struct Sweep {
    maxima: [f32; 2],
    first: [u8; 2],
    confident: usize,
}

fn sweep(net: &Network, scale: f32) -> Result<Sweep, ModelError> {
    let mut result = Sweep {
        maxima: [0.; 2],
        first: [0; 2],
        confident: 0,
    };
    for bits in 0..=u8::MAX {
        let input: [f32; 8] = std::array::from_fn(|i| scale * f32::from((bits >> i) & 1));
        let scores = net.run(&input)?;
        assert_eq!(scores.len(), 2);
        assert!((scores[0] + scores[1] - 1.).abs() < 1e-6);
        for (i, &value) in scores.iter().enumerate() {
            if value > result.maxima[i] {
                result.maxima[i] = value;
                result.first[i] = bits;
            }
        }
        result.confident += usize::from(scores.iter().any(|&v| v >= 0.99));
    }
    Ok(result)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let net = Network::from_onnx(&std::fs::read("crates/plimzi-dnn/tests/data/edges.onnx")?)?;
    for (scale, expected, count) in [
        (1., [0.5621765, 0.7772999], 0),
        (8., [0.97702265, 0.99973875], 8),
    ] {
        let result = sweep(&net, scale)?;
        println!("scale {scale}, {result:?}");
        assert_eq!(result.first, [72, 23]);
        assert_eq!(result.confident, count);
        for (observed, reference) in result.maxima.into_iter().zip(expected) {
            assert!((observed - reference).abs() < 1e-6);
        }
    }
    Ok(())
}
