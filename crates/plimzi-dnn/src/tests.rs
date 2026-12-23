use super::*;
use wire::*;
fn fixture() -> Model {
    let value = |name: &str| Value {
        name: name.into(),
        kind: Some(Type {
            tensor: Some(TensorType {
                dtype: 1,
                shape: Some(Shape {
                    dims: [1, 2]
                        .map(|size| Dimension {
                            size,
                            symbol: String::new(),
                        })
                        .to_vec(),
                }),
            }),
        }),
    };
    let node = |op: &str, inputs: &[&str], output: &str| Node {
        op: op.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: vec![output.into()],
        ..Default::default()
    };
    Model {
        ir: 7,
        opsets: vec![Opset {
            version: 13,
            domain: String::new(),
        }],
        graph: Some(Graph {
            name: "classifier".into(),
            inputs: vec![value("x")],
            outputs: vec![value("y")],
            nodes: vec![
                node("MatMul", &["x", "w"], "a"),
                node("Add", &["a", "b"], "c"),
                node("Relu", &["c"], "d"),
                node("Softmax", &["d"], "y"),
            ],
            weights: vec![
                Weight {
                    name: "w".into(),
                    dtype: 1,
                    dims: vec![2, 2],
                    values: vec![1., 0., -1., 2.],
                    ..Default::default()
                },
                Weight {
                    name: "b".into(),
                    dtype: 1,
                    dims: vec![2],
                    raw: [0f32, -3.].into_iter().flat_map(f32::to_le_bytes).collect(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }),
    }
}
#[test]
fn predicts_known_class_and_rejects_bad_data() {
    let bytes = fixture().encode_to_vec();
    let model = Network::from_onnx(&bytes).unwrap();
    let result = model.run(&[1., 2.]).unwrap();
    assert!((result[1] - 0.7310586).abs() < 1e-6);
    assert_eq!(model.run(&[1.]), Err(InvalidInput));
    assert_eq!(model.run(&[1., f32::NAN]), Err(NonFinite));
    for end in 0..bytes.len() {
        assert!(Network::from_onnx(&bytes[..end]).is_err());
    }
    assert!(matches!(
        Network::from_onnx(&vec![0; 1_048_577]),
        Err(LimitExceeded)
    ));
    let mut bad = fixture();
    bad.opsets[0].version = 14;
    assert!(matches!(
        Network::from_onnx(&bad.encode_to_vec()),
        Err(Unsupported)
    ));
    let mut bad = fixture();
    bad.graph.as_mut().unwrap().weights[0].dims[1] = i64::MAX;
    assert!(matches!(
        Network::from_onnx(&bad.encode_to_vec()),
        Err(InvalidModel)
    ));
}

#[test]
fn normalizes_interleaved_input_to_channel_planes() {
    let view = ImageView::from_bytes(2, 1, plimzi_core::PixelFormat::Rgb8, 6, &[1, 2, 3, 4, 5, 6])
        .unwrap();
    let x = blob(view, &[1., 2., 3.], 2.).unwrap();
    assert_eq!(x.shape(), [1, 3, 1, 2]);
    assert_eq!(x.data(), [0., 6., 0., 6., 0., 6.]);
}

#[test]
fn suppresses_overlapping_windows_and_collapses_character_runs() {
    let mut model = fixture();
    let graph = model.graph.as_mut().unwrap();
    graph.weights[0].values = vec![1., 0., 0., 1.];
    graph.weights[1].raw = vec![0; 8];
    let net = Network::from_onnx(&model.encode_to_vec()).unwrap();
    let view =
        ImageView::from_bytes(3, 1, plimzi_core::PixelFormat::Gray8, 3, &[0, 100, 200]).unwrap();
    let window = Window {
        width: 2,
        height: 1,
    };
    assert_eq!(net.detect(view, window, 1, 0.5, 0.2).unwrap().len(), 1);
    assert_eq!(net.detect(view, window, 1, 0.5, 0.4).unwrap().len(), 2);
    assert!(net.detect(view, window, 0, 0., 0.2).is_err());
    let line = ImageView::from_bytes(
        8,
        1,
        plimzi_core::PixelFormat::Gray8,
        8,
        &[0, 255, 0, 255, 255, 0, 0, 255],
    )
    .unwrap();
    assert_eq!(net.read_line(line, 2, &['A']).unwrap(), "AA");
    assert!(net.read_line(line, 2, &['x', 'y']).is_err());
}

#[test]
fn reconstructs_tiles_from_an_onnx_matrix_and_checks_budget() {
    let mut model = fixture();
    let graph = model.graph.as_mut().unwrap();
    graph.nodes.truncate(1);
    graph.weights.truncate(1);
    graph.nodes[0].outputs[0] = "y".into();
    graph.inputs[0]
        .kind
        .as_mut()
        .unwrap()
        .tensor
        .as_mut()
        .unwrap()
        .shape
        .as_mut()
        .unwrap()
        .dims[1]
        .size = 1;
    graph.outputs[0]
        .kind
        .as_mut()
        .unwrap()
        .tensor
        .as_mut()
        .unwrap()
        .shape
        .as_mut()
        .unwrap()
        .dims[1]
        .size = 4;
    graph.weights[0].dims = vec![1, 4];
    graph.weights[0].values = vec![1.; 4];
    let net = Network::from_onnx(&model.encode_to_vec()).unwrap();
    let view = ImageView::from_bytes(2, 1, plimzi_core::PixelFormat::Gray8, 2, &[20, 210]).unwrap();
    assert_eq!(
        net.upscale(view, 1, 2, 8).unwrap().as_bytes(),
        [20, 20, 210, 210, 20, 20, 210, 210]
    );
    assert_eq!(net.upscale(view, 1, 2, 7), Err(LimitExceeded));
    assert_eq!(net.upscale(view, 0, 2, 8), Err(InvalidInput));
}

#[test]
fn retrieves_labeled_orientation_and_rejects_invalid_views() {
    let model = Network::from_onnx(&fixture().encode_to_vec()).unwrap();
    let mut gallery = PoseIndex::new(&model, 1, 2).unwrap();
    let image =
        |data| ImageView::from_bytes(1, 2, plimzi_core::PixelFormat::Gray8, 2, data).unwrap();
    let front = ObjectView {
        class: 7,
        rotation: [1., 0., 0., 0.],
    };
    let back = ObjectView {
        class: 7,
        rotation: [0., 0., 1., 0.],
    };
    let a = image(&[255, 7, 0]);
    let b = image(&[0, 7, 255]);
    assert_eq!(gallery.nearest(a, 1.).unwrap(), None);
    gallery.insert(front, a).unwrap();
    assert_eq!(gallery.nearest(b, 0.1).unwrap(), None);
    gallery.insert(back, b).unwrap();
    assert_eq!(gallery.nearest(b, 0.).unwrap(), Some((back, 0.)));
    assert_eq!(
        gallery
            .nearest(image(&[250, 0, 1]), 0.1)
            .unwrap()
            .unwrap()
            .0,
        front
    );
    assert!(
        gallery
            .insert(
                ObjectView {
                    rotation: [0.; 4],
                    ..back
                },
                a
            )
            .is_err()
    );
    assert!(PoseIndex::new(&model, 2, 2).is_err());
}

const EDGES: &[u8] = include_bytes!("../tests/data/edges.onnx");

#[test]
fn convolution_matches_onnx_reference_and_runtime() {
    let net = Network::from_onnx(EDGES).unwrap();
    assert_eq!(net.input_shape(), [1, 1, 2, 4]);
    assert_eq!(net.output_shape(), [1, 2]);
    assert!(PoseIndex::new(&net, 2, 4).is_err());
    let scores = net.run(&[0., 1., 0., 2., 1., 1., 1., 0.]).unwrap();
    for (actual, expected) in scores.iter().zip([0.43782347, 0.5621765]) {
        assert!((actual - expected).abs() < 1e-6);
    }
    assert_eq!(net.run(&[0.; 7]), Err(InvalidInput));
}

#[test]
fn rejects_malformed_kernel_attributes_and_output_layout() {
    for case in 0..5 {
        let mut model = Model::decode(EDGES).unwrap();
        let graph = model.graph.as_mut().unwrap();
        match case {
            0 => {
                graph.nodes[2]
                    .attributes
                    .iter_mut()
                    .find(|a| a.name == "strides")
                    .unwrap()
                    .ints[0] = 0
            }
            1 => graph.nodes[0].attributes[0].ints[2] = -1,
            2 => graph.weights[0].dims[1] = i64::MAX,
            3 => graph.nodes[4].attributes[0].integer = Some(2),
            _ => graph.outputs[0].kind = graph.inputs[0].kind.clone(),
        }
        assert!(Network::from_onnx(&model.encode_to_vec()).is_err());
    }
}

#[test]
fn average_pool_ignores_padding_and_limits_work_before_allocation() {
    let mut model = Model::decode(EDGES).unwrap();
    let node = &mut model.graph.as_mut().unwrap().nodes[2];
    node.op = "AveragePool".into();
    node.attributes.push(Attribute {
        name: "pads".into(),
        kind: 7,
        ints: vec![1, 1, 0, 0],
        ..Default::default()
    });
    let mut shape = vec![1, 1, 3, 3];
    let mut budget = 15;
    assert!(matches!(
        spatial::Spatial::parse(node, &mut shape, &mut HashMap::new(), &mut budget),
        Err(LimitExceeded)
    ));
    let mut budget = 16;
    let plan = spatial::Spatial::parse(
        node,
        &mut vec![1, 1, 3, 3],
        &mut HashMap::new(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(
        plan.apply(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]),
        [1., 2.5, 5.5, 7.]
    );
    assert_eq!(budget, 0);
}

#[test]
fn matches_padded_keypoint_crops_by_unit_embedding() {
    use plimzi_core::{ImageView, PixelFormat};
    let net = Network::from_onnx(EDGES).unwrap();
    let patch =
        ImageView::from_bytes(4, 2, PixelFormat::Gray8, 4, &[0, 255, 0, 0, 0, 255, 0, 0]).unwrap();
    let frame = ImageView::from_bytes(
        6,
        2,
        PixelFormat::Gray8,
        6,
        &[99, 0, 255, 0, 0, 32, 98, 0, 255, 0, 0, 65],
    )
    .unwrap();
    let feature = net.descriptor(patch).unwrap();
    assert!((feature.iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(
        net.descriptor(frame.crop(1, 0, 4, 2).unwrap()).unwrap(),
        feature
    );
    assert_ne!(
        net.descriptor(frame.crop(2, 0, 4, 2).unwrap()).unwrap(),
        feature
    );
    assert_eq!(net.descriptor(frame), Err(ModelError::InvalidInput));
}

#[test]
fn grouped_convolution_uses_local_weights_and_separate_input_planes() {
    let node = Node {
        op: "Conv".into(),
        inputs: vec!["x".into(), "w".into()],
        attributes: vec![Attribute {
            name: "group".into(),
            kind: 2,
            integer: Some(2),
            ..Default::default()
        }],
        ..Default::default()
    };
    let plan = |groups, channels, outputs| {
        let mut node = node.clone();
        node.attributes[0].integer = Some(groups);
        let mut weights = HashMap::from([(
            "w".into(),
            (vec![outputs, 2, 1, 1], vec![1., 2., 3., 4., 5., 6., 7., 8.]),
        )]);
        spatial::Spatial::parse(&node, &mut vec![1, channels, 1, 1], &mut weights, &mut 8)
    };
    let conv = plan(2, 4, 4).unwrap();
    assert_eq!(conv.apply(&[1., 2., 3., 4.]), [5., 11., 39., 53.]);
    for (g, c, m) in [(0, 4, 4), (-1, 4, 4), (2, 3, 4), (1, 4, 4), (2, 4, 3)] {
        assert!(matches!(plan(g, c, m), Err(InvalidModel)));
    }
}

#[test]
fn spatial_softmax_normalizes_only_the_selected_axis() {
    let mut model = Model::decode(EDGES).unwrap();
    let graph = model.graph.as_mut().unwrap();
    graph.weights.clear();
    graph.nodes.drain(..5);
    graph.nodes[0].inputs = vec!["x".into()];
    graph.outputs[0].kind = graph.inputs[0].kind.clone();
    let values = [1000., 1000., 1000., 1000., -1000., -1000., -1000., -1000.];
    let run = |m: &Model| Network::from_onnx(&m.encode_to_vec())?.run(&values);
    assert_eq!(run(&model).unwrap(), [0.25; 8]);
    for axis in [2, -2, 4, -5] {
        model.graph.as_mut().unwrap().nodes[0].attributes = vec![Attribute {
            name: "axis".into(),
            kind: 2,
            integer: Some(axis),
            ..Default::default()
        }];
        if axis.abs() == 2 {
            assert_eq!(run(&model).unwrap(), [1., 1., 1., 1., 0., 0., 0., 0.]);
        } else {
            assert_eq!(run(&model), Err(InvalidModel));
        }
    }
}

#[test]
fn applies_inference_normalization_and_activations() {
    let mut model = fixture();
    let g = model.graph.as_mut().unwrap();
    g.weights = ["gamma", "bias", "mean", "var"]
        .into_iter()
        .zip([[2., 1.], [0., 1.], [1., 2.], [3., 8.]])
        .map(|(name, v)| Weight {
            name: name.into(),
            dtype: 1,
            dims: vec![2],
            values: v.to_vec(),
            ..Default::default()
        })
        .collect();
    let attr = |name: &str, value| Attribute {
        name: name.into(),
        kind: 1,
        float: Some(value),
        ..Default::default()
    };
    g.nodes[0].op = "BatchNormalization".into();
    g.nodes[0].inputs = ["x", "gamma", "bias", "mean", "var"]
        .map(String::from)
        .to_vec();
    g.nodes[0].attributes = vec![attr("epsilon", 1.)];
    g.nodes[1].inputs.pop();
    g.nodes[1].op = "LeakyRelu".into();
    g.nodes[1].attributes = vec![attr("alpha", 0.25)];
    g.nodes[2].op = "Identity".into();
    g.nodes[3].op = "Tanh".into();
    let net = Network::from_onnx(&model.encode_to_vec()).unwrap();
    assert_eq!(net.run(&[-3., 5.]).unwrap(), [(-1f32).tanh(), 2f32.tanh()]);
    model.graph.as_mut().unwrap().weights[3].values[0] = -1.;
    assert!(Network::from_onnx(&model.encode_to_vec()).is_err());
}

#[test]
fn broadcasts_constants_on_matching_axes_only() {
    for (op, dims, values, expected) in [
        (
            "Mul",
            vec![2, 1, 1],
            vec![2., 3.],
            vec![2., 2., 2., 2., 3., 3., 3., 3.],
        ),
        (
            "Add",
            vec![2],
            vec![2., 3.],
            vec![3., 4., 3., 4., 3., 4., 3., 4.],
        ),
        ("Div", vec![], vec![2.], vec![0.5; 8]),
        (
            "Sub",
            vec![2, 1],
            vec![2., 3.],
            vec![-1., -1., -2., -2., -1., -1., -2., -2.],
        ),
    ] {
        let node = Node {
            op: op.into(),
            inputs: vec!["x".into(), "w".into()],
            ..Default::default()
        };
        let mut weights = HashMap::from([("w".into(), (dims, values))]);
        let plan = pointwise::Plan::parse(&node, &[1, 2, 2, 2], &mut weights).unwrap();
        let mut data = [1.; 8];
        plan.apply(&mut data);
        assert_eq!(data.as_slice(), expected);
        weights.insert("w".into(), (vec![3], vec![0.; 3]));
        assert!(pointwise::Plan::parse(&node, &[1, 2, 2, 2], &mut weights).is_err());
    }
}

#[test]
fn reuses_activations_in_operand_order_and_rejects_invalid_edges() {
    let mut model = fixture();
    let g = model.graph.as_mut().unwrap();
    g.weights.clear();
    g.nodes.truncate(2);
    g.nodes[0].op = "Mul".into();
    g.nodes[0].inputs = vec!["x".into(), "x".into()];
    g.nodes[1].op = "Sub".into();
    g.nodes[1].inputs = vec!["x".into(), "a".into()];
    g.nodes[1].outputs = vec!["y".into()];
    let run = |m: &Model| Network::from_onnx(&m.encode_to_vec())?.run(&[-2., 3.]);
    assert_eq!(run(&model).unwrap(), [-6., -6.]);
    for bad in ["a", "y", "unknown"] {
        let mut broken = model.clone();
        broken.graph.as_mut().unwrap().nodes[0].inputs[1] = bad.into();
        assert!(run(&broken).is_err());
    }
    model.graph.as_mut().unwrap().nodes[1].inputs[1] = "x".into();
    assert_eq!(run(&model), Err(InvalidModel));
}

#[test]
fn checks_branch_shapes_and_limits_before_execution() {
    let mut model = Model::decode(EDGES).unwrap();
    let g = model.graph.as_mut().unwrap();
    g.weights.clear();
    g.nodes.truncate(2);
    g.nodes[0] = Node {
        op: "Flatten".into(),
        inputs: vec!["x".into()],
        outputs: vec!["flat".into()],
        ..Default::default()
    };
    g.nodes[1] = Node {
        op: "Add".into(),
        inputs: vec!["x".into(), "flat".into()],
        outputs: vec![g.outputs[0].name.clone()],
        ..Default::default()
    };
    let load = |m: &Model| Network::from_onnx(&m.encode_to_vec()).map(|_| ());
    assert_eq!(load(&model), Err(Unsupported));
    let join = &mut model.graph.as_mut().unwrap().nodes[1];
    join.op = "Concat".into();
    join.attributes = vec![Attribute {
        name: "axis".into(),
        kind: 2,
        integer: Some(1),
        ..Default::default()
    }];
    assert_eq!(load(&model), Err(InvalidModel));
    model.graph.as_mut().unwrap().nodes[1].inputs = vec!["flat".into(); 8193];
    assert_eq!(load(&model), Err(LimitExceeded));
}

const LAYOUT: &[u8] = include_bytes!("../tests/data/layout.onnx");

#[test]
fn reorders_planes_like_onnx_runtime() {
    let net = Network::from_onnx(LAYOUT).unwrap();
    assert_eq!(
        net.run(&[0., 1., 2., 3., 4., 5.]).unwrap(),
        [0., 3., 1., 4., 2., 5.]
    );
}

#[test]
fn rejects_invalid_shape_constants_and_axes() {
    let reject = |change: fn(&mut Graph)| {
        let mut model = Model::decode(LAYOUT).unwrap();
        change(model.graph.as_mut().unwrap());
        assert!(Network::from_onnx(&model.encode_to_vec()).is_err());
    };
    reject(|g| g.weights[0].raw.truncate(23));
    reject(|g| g.weights[0].raw[8..16].copy_from_slice(&(-1i64).to_le_bytes()));
    reject(|g| g.weights[0].raw[8..16].copy_from_slice(&4i64.to_le_bytes()));
    reject(|g| g.weights[1].integers = vec![-1, 4]);
    reject(|g| g.weights[1].integers = vec![-6, 2]);
    reject(|g| g.weights[2].integers = vec![1, -1]);
    reject(|g| g.nodes[2].attributes[0].ints[1] = 0);
    reject(|g| g.nodes[2].attributes[0].ints[1] = 5);
}
