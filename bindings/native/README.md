# Native image bridge

This separate Rust package exports two packed image operations via [plimzi.h](plimzi.h). Build from this directory with Rust 1.85 or newer. Verify the library and its caller contract on Linux with a C11 compiler.

```sh
cargo build --locked --release
cc -std=c11 -Wall -Wextra -Werror test.c -Ltarget/release -lplimzi_native -o target/test
LD_LIBRARY_PATH=target/release target/test
```

The [C example](test.c) repeats the first tutorial with caller-owned arrays. Pass exact byte lengths. Both arrays must be initialized, disjoint and valid for the call. A successful call returns zero. The test checks the actual pixels, overlapping storage, null input, overflow and an invalid operation. This interface is experimental. Rebuild the library and its wrappers from the same revision.
