"""Write a review inventory of resolved Rust dependencies to stdout."""
import json
from pathlib import Path
import subprocess


def inventory():
    root = Path(__file__).resolve().parents[1]
    for workspace in [".", "bindings/native", "bindings/js", "bindings/python", "fuzz"]:
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--locked", "--all-features"],
            cwd=root / workspace,
        ))
        for package in metadata["packages"]:
            if package["source"] is None:
                continue
            yield {
                "workspace": workspace,
                "crate": package["name"],
                "version": package["version"],
                "license": package["license"],
                "license_file": package["license_file"],
                "repository": package["repository"],
                "source": package["source"],
            }


if __name__ == "__main__":
    print(json.dumps(sorted(inventory(), key=lambda row: (
        row["workspace"], row["crate"], row["version"]
    )), indent=2))
