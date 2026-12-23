"""Check the migration map and open gaps against each frozen inventory."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
inventory = json.loads((root / "reference/inventory.json").read_text(encoding="utf8"))
by_tag = {
    tag: set(release["opencv_modules"]) | set(release["opencv_contrib_modules"])
    for tag, release in inventory.items()
}
expected = set().union(*by_tag.values())
sections = {
    "Migration map": set(),
    "Unsupported directories": set(),
    "Excluded directories": set(),
}
section = None
coverage = (root / "COVERAGE.md").read_text(encoding="utf8")
for row in coverage.splitlines():
    if row.startswith("## "):
        section = sections.get(row[3:])
    if section is None or not row.startswith("| ") or row.startswith(("| ---", "| Upstream")):
        continue
    section.update(row.split("|")[1].strip().split(", "))

mapped = sections["Migration map"]
pending = sections["Unsupported directories"]
excluded = sections["Excluded directories"]
listed = mapped | pending | excluded
overlap = (mapped & pending) | (mapped & excluded) | (pending & excluded)
if overlap:
    raise SystemExit(f"Directories listed in multiple sections {sorted(overlap)}")
if expected != listed:
    raise SystemExit(f"Missing {sorted(expected-listed)}, unknown {sorted(listed-expected)}")
if f"**{len(mapped)} of {len(expected)} distinct names**" not in coverage:
    raise SystemExit("Update the directory counts at the top of COVERAGE.md")
for label, names in [*by_tag.items(), ("All distinct names", expected)]:
    print(f"{label} — {len(names & mapped)} mapped, {len(names & pending)} unsupported, "
          f"{len(names & excluded)} excluded, {len(names)} total")
print("Unsupported directories", ", ".join(sorted(pending)))
print("Excluded directories", ", ".join(sorted(excluded)))
