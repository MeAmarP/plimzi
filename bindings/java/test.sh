#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${JAVA_HOME:?Set JAVA_HOME to the JDK directory}"
cargo build --manifest-path ../native/Cargo.toml --locked --release
mkdir -p build
"$JAVA_HOME/bin/javac" -h build -d build Plimzi.java Test.java
cc -Wall -Wextra -Werror -fPIC -shared -Ibuild -I"$JAVA_HOME/include" \
   -I"$JAVA_HOME/include/linux" bridge.c -L../native/target/release \
   -lplimzi_native -o build/libplimzi_jni.so
LD_LIBRARY_PATH=../native/target/release "$JAVA_HOME/bin/java" \
    -Xcheck:jni -Djava.library.path=build -cp build Test
