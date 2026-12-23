# Native boundary review

This source review covers the handwritten unsafe blocks in Plimzi. It
excludes generated bindings, driver internals and dependency implementations.
Repeat it when changing layouts, kernel arguments or supported operations.

## Driver and device calls

[CUDA](../crates/plimzi-cuda/src/lib.rs) probes the driver and NVRTC
through the system loader. Only use trusted library paths. The host plan
checks secondary image layouts and operation parameters. Input and output
sizes fit signed 32-bit indices. The launch passes three device pointers
and seven u32 values in [kernel order](../crates/plimzi-cuda/src/image.cu).
The kernel guards the output index. Packed cascades have six bytes per
validated stage. Buffers live through the synchronized result copy.
Check these conditions together whenever the device signature changes.
Run `cargo test -p plimzi-cuda --features cuda -- --include-ignored`
on Linux x86-64 with a CUDA driver and NVRTC. This exercises hardware
equivalence, without providing a proof of device memory safety.

The Rust SIMD and wgpu paths use safe library APIs. The
[backend tests](../reference/BENCHMARKS.md#host-to-host-backend-comparison)
check scalar equivalence, including partial vectors and padded input.
