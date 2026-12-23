"""Cross-check local video frame counts against ffprobe without saving frames."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys


def check(binary, image, clip):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-select_streams", "V:0", "-count_frames", "-show_streams",
        "-of", "json", str(clip.resolve()),
    ])
    stream, = json.loads(probe)["streams"]
    result = subprocess.check_output(
        [binary, image, clip, "--csv"], text=True
    ).strip().split(",")
    iw, ih, threshold, w, h, count, last = map(int, result[:7])
    width, height = stream["width"], stream["height"]
    if any(item.get("rotation", 0) % 180 for item in stream.get("side_data_list", [])):
        width, height = height, width
    if (w, h, count) != (width, height, int(stream["nb_read_frames"])):
        raise ValueError(f"decoded layout or count differs from ffprobe for {clip.name}")
    rate = stream["r_frame_rate"]
    if rate == stream["avg_frame_rate"] and rate != "0/0":
        expected = (count - 1) * 1_000_000_000 / Fraction(rate)
        if abs(last - expected) > 1_000_000:
            raise ValueError(f"unexpected constant-rate timestamp for {clip.name}")
    return [clip.name, iw, ih, threshold, w, h, count, last, result[7]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--pinned", action="store_true", help="check fruits.jpg and tree.avi")
    args = parser.parse_args()
    if not args.image.is_file() or any(not clip.is_file() for clip in args.clips):
        parser.error("expected regular local files")
    build = subprocess.run([
        "cargo", "build", "--locked", "--release", "--features", "formats,ffmpeg",
        "--example", "local_media", "--message-format=json",
    ], check=True, stdout=subprocess.PIPE, text=True)
    binary, = [entry["executable"] for entry in map(json.loads, build.stdout.splitlines())
               if entry.get("executable") and entry["target"]["name"] == "local_media"]
    writer = csv.writer(sys.stdout)
    writer.writerow(["clip", "image_width", "image_height", "otsu", "width",
                     "height", "frames", "last_ns", "peak_foreground_fraction"])
    for clip in args.clips:
        row = check(binary, args.image, clip)
        if args.pinned and (row[1:7] != [512, 480, 82, 320, 240, 68]
                            or not 0.32 < float(row[8]) < 0.38):
            raise ValueError("unexpected reference sample measurements")
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
