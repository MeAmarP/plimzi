# Native boundary review

This source review covers the handwritten unsafe blocks in Plimzi. It
excludes generated bindings, driver internals and dependency implementations.
Repeat it when changing layouts, kernel arguments or supported operations.

## C callers

[The header](../bindings/native/plimzi.h) requires initialized, live,
disjoint buffers with exact packed lengths. The caller is responsible for
allocation provenance, access rights and lifetime. The Rust bridge checks
nulls, operation, byte lengths, overflow and overlap before constructing
slices. The slices stay inside the call. Rust unwinds are caught at the
entry point. Aborts and invalid pointers cannot be recovered there.

From `bindings/native`, run the [C11 test](../bindings/native/README.md),
then `cargo +nightly miri test --locked` with Miri and rust-src installed.
The Rust test checks adjacent slices in both orders and rejected partial
overlap in a live allocation. Miri checks those Rust calls only. Run the
binding jobs separately to verify each language's packing and return codes.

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
