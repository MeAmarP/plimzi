#!/usr/bin/env bash
# Run from the workspace root with matching opencv, opencv_contrib and opencv_extra clones.
set -euo pipefail
tag=${1:?expected version}
work=$(realpath "${2:?expected scratch directory}")
main="$work/opencv-$tag"
contrib="$work/opencv_contrib-$tag"
build="$work/build-$tag"

python3 - "$tag" "$work" <<'PY'
import json, pathlib, subprocess, sys
tag, work = sys.argv[1:]
with open("reference/inventory.json") as f:
    pinned = json.load(f)[tag]
for repo in ("opencv", "opencv_contrib", "opencv_extra"):
    path = pathlib.Path(work, repo + "-" + tag)
    head = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if head != pinned[repo]:
        sys.exit(f"Unexpected {repo} revision {head}")
    if repo != "opencv_extra":
        modules = sorted(p.name for p in (path / "modules").iterdir() if p.is_dir())
        if modules != pinned[repo + "_modules"]:
            sys.exit(f"Module inventory mismatch for {repo}")
PY

cmake -S "$main" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DOPENCV_EXTRA_MODULES_PATH="$contrib/modules" -DBUILD_LIST=core,imgproc \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF \
    -DCPU_DISPATCH= -DBUILD_SHARED_LIBS=ON
cmake --build "$build" --target opencv_imgproc --parallel "${JOBS:-2}"
c++ -std=c++17 reference/pipeline.cpp -I"$main/modules/core/include" \
    -I"$main/modules/imgproc/include" -I"$main/modules/geometry/include" -I"$build" -L"$build/lib" \
    -Wl,-rpath,"$build/lib" -lopencv_imgproc -lopencv_core -o "$build/reference"
(cd "$build" && ./reference)
cargo run --locked --example pipeline -- "$build/input.ppm" "$build/actual.pgm"
cmp "$build/expected.pgm" "$build/actual.pgm"

cargo run --locked --example verify_filters -- "$build"

photo="$main/samples/data/fruits.jpg"
echo "9c031d80a1c52da5eca790db896baffec6a7e52bf786cdb7bbfca5c7f880e6a1  $photo" | sha256sum --check
(
    masks=$(mktemp -d)
    trap 'rm -f "$masks/fruit.pgm" && rmdir "$masks"' EXIT
    cargo run --locked --features formats --example segment -- "$photo" "$masks/fruit.pgm"
    python3 - "$masks/fruit.pgm" <<'PYTHON'
import pathlib, sys
magic, size, depth, pixels = pathlib.Path(sys.argv[1]).read_bytes().split(b"\n", 3)
if (magic, size, depth) != (b"P5", b"512 480", b"255") or len(pixels) != 512 * 480:
    sys.exit("Unexpected mask layout")
if set(pixels) != {0, 255} or pixels.count(255) != 113682:
    sys.exit("Bright region mask changed on the pinned fruit photo")
PYTHON
)
cargo run --locked --features video,photo,formats --example verify_motion -- "$photo"

extra="$work/opencv_extra-$tag"
sequence=testdata/cv/rgbd/dynafu/depth
test -z "$(git -C "$extra" status --porcelain -- "$sequence")"
cargo run --locked --features geometry,ptcloud,formats --example verify_depth -- "$extra/$sequence"

clip="$main/samples/data/tree.avi"
echo "4666099d0f704e310047b2f0a5ec9f936cb76a7271de9a2e70a0c57f82ac82dc  $clip" | sha256sum --check
python3 reference/check_media.py --pinned "$photo" "$clip"
cargo test --locked -p plimzi-video --features ffmpeg --lib local_reads -- --ignored
bash reference/vendor.sh "$main" "$contrib" "$build"
cargo run --locked --features contrib,photo,formats --example verify_detail -- "$photo"
python3 reference/check_lbp.py "$main"
