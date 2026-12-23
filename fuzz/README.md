# Reader robustness checks

From the checkout root on Linux x86-64, install a nightly Rust toolchain
with rust-src and run these commands.

```sh
cargo +nightly install cargo-fuzz --version 0.13.2 --locked
RUNS=10000 bash fuzz/check.sh
```

This separate workspace keeps libFuzzer out of shipped dependencies.
The script generates tiny RGB, grayscale, 16-bit and numeric records under
`fuzz/corpus/readers`. The ONNX fixture directory is a second, read-only
seed source. Each input exercises the image, animation, metadata, tensor
and model readers under AddressSanitizer. It checks raster and frame limits
on successful results. The 4 KiB input, 64 KiB raster, four-frame and
1 KiB metadata limits are test settings. Decoder scratch space, sanitizer
overhead and the evolving corpus also count toward the 1 GiB process
limit. Each case has a ten-second timeout.

CI uses a short run. Increase RUNS for longer local checks. Treat failures
as private until reviewed. Preserve the local artifact, reproduce under the
same limits, add a small deterministic Rust regression test and rerun both
the saved case and corpus. Generated corpora and artifacts stay untracked.
