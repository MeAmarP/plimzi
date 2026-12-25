# Dependency and fixture review

Plimzi is licensed under the [Apache License 2.0](LICENSE). The owner
approved this inventory for the `0.1.0-alpha.1` Rust source release.
Review any additional artifacts separately before distribution.

## Rust sources

Run `python3 reference/dependencies.py > dependencies.json` outside your
staging area. The script reads locked Cargo metadata for the main workspace,
the Python binding and fuzz tools. It lists each external crate,
version, declared license, source and repository per workspace. It includes
development tools and target-specific dependencies. Use
`cargo tree --locked -e normal --target <triple> --features <features>`
to identify a particular build. Review source license files and required
notices for every distributed artifact before release.

## Data and tools

| Material | Origin and distribution |
| --- | --- |
| Tutorial photos | Both photographers released their images under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). In `docs/images/`, `coffee.jpg` is a JPEG conversion of Rachel Michetti’s [coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) and `chelsea.png` is Stefan van der Walt’s [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea). [Original PNGs in scikit-image v0.24.0](https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data). |
| OpenCV comparison | [Pinned source and data revisions](reference/inventory.json). The photograph `samples/data/fruits.jpg`, clip `samples/data/tree.avi` and DynaFu depth frames from `opencv_extra/testdata/cv/rgbd/dynafu/depth` stay in external checkouts. [The comparison script](reference/compare.sh) verifies the media hashes and source revisions. |
| SSD and RT-DETR | [CPU comparison](reference/check_detectors.py) uses [TorchVision 0.21 SSD300 VGG16](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/ssd.py) for the prior configuration and [PekingU RT-DETR R50vd](https://huggingface.co/PekingU/rtdetr_r50vd) with Transformers 4.49.0. Python packages, model configuration and weights are external. The script records the SHA-256 digests. |
| LBP cascades | The [CPU detector](crates/plimzi-objdetect/src/cascade.rs) interprets the OpenCV XML stump format and clockwise bit order. The OpenCV Java test cascade and sample photographs stay in external pinned source trees. XML parsing uses `roxmltree` 0.20. |
| Protobuf mappings | The supported field numbers in [wire.rs](crates/plimzi-dnn/src/wire.rs) were checked against the OpenCV 5.1.0 ONNX schema. The Rust parser uses prost. |
| ONNX and TFLite fixtures | [Edge classifier](reference/model.py), [two-frame change detector](reference/motion_model.py) and [ReLU](reference/lite_model.py) have synthetic weights or no weights. They ship as small test files. Rebuild with Python, NumPy, ONNX, ONNX Runtime, tflite and flatbuffers. |
| Images and animations | Local tests use generated samples. The inline APNG and animated WebP in [animation.rs](crates/plimzi-imgcodecs/src/formats/animation.rs) are synthetic Pillow 9 outputs. The fuzz seed generator uses local encoders. |
| Fonts, models and camera media | Supplied at runtime by the caller. Check permissions for each intended use before sharing outputs or adding fixtures. No pretrained weights ship with Plimzi. |
| Runtime and build tools | Review enabled [Python extras](bindings/python/pyproject.toml), ONNX Runtime shared library and its distribution notices, FFmpeg build configuration, GPU drivers, CUDA and NVRTC separately. A Cargo dependency list does not cover them. |

The [vendor workers](adapters/README.md) link separately to installed
OpenCV core and the selected contrib module. Review redistribution terms
for OpenCV, CANN or FastCV and the associated runtime on the target.
No SDK, prebuilt worker or vendor library is bundled.
