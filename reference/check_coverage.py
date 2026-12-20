"""Ensure every frozen upstream directory has an explicit workflow or gap."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
inventory = json.loads((root / "reference/inventory.json").read_text(encoding="utf8"))
expected = {
    module
    for release in inventory.values()
    for key in ("opencv_modules", "opencv_contrib_modules")
    for module in release[key]
}
listed = set()
for row in (root / "COVERAGE.md").read_text(encoding="utf8").splitlines():
    if not row.startswith("| ") or row.startswith(("| ---", "| Upstream")):
        continue
    listed.update(row.split("|")[1].strip().split(", "))

if expected != listed:
    raise SystemExit(f"Missing {sorted(expected-listed)}, unknown {sorted(listed-expected)}")
print(f"Accounted for {len(expected)} distinct module directory names")
