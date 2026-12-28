"""Compare completed local ScrollRead map tiles. No model or scan is loaded."""

import argparse
import json
from pathlib import Path

import numpy as np

from .maps import Map


def inventory(root):
    found = {}
    for kind in ("ink", "papyrus"):
        for file in root.glob(f"*/{kind}/.zarray"):
            folder = file.parent
            if any(folder.glob("*.part")):
                raise ValueError(f"Unfinished tile in {folder}")
            found[folder.parent.name, kind] = Map(folder)
    if not found or any((name, kind) not in found for name, _ in found for kind in ("ink", "papyrus")):
        raise ValueError(f"Expected paired ink and papyrus maps under {root}")
    return found


def metadata(root):
    data = json.loads((root / "about.json").read_text(encoding="utf8"))
    data.pop("directml", None)
    return data


def compare(reference, candidate):
    """Report differences on like-for-like maps including any changes in missing data."""
    reference, candidate = Path(reference), Path(candidate)
    if metadata(reference) != metadata(candidate):
        raise ValueError("Different reading configurations")
    left, right = inventory(reference), inventory(candidate)
    if left.keys() != right.keys():
        raise ValueError("Different map sets")
    totals = {}
    for name, kind in sorted(left):
        a, b = left[name, kind], right[name, kind]
        if (a.shape, a.edge, a.about) != (b.shape, b.edge, b.about):
            raise ValueError(f"Incompatible metadata for {name}/{kind}")
        tiles = a.tiles()
        if tiles != b.tiles():
            raise ValueError(f"Different tile sets for {name}/{kind}")
        if kind == "ink" and tiles != left[name, "papyrus"].tiles():
            raise ValueError(f"Incomplete tile pairs for {name}")
        t = totals.setdefault(kind, dict(tiles=0, encoded_identical=0, pixels=0, changed=0, maximum=0, coverage_changes=0))
        for row, column in tiles:
            i, j = row * a.edge, column * a.edge
            if not (0 <= i < a.shape[0] and 0 <= j < a.shape[1]):
                raise ValueError(f"Tile outside the map for {name}/{kind}")
            path = f"{row}.{column}"
            t["encoded_identical"] += int((a.folder / path).read_bytes() == (b.folder / path).read_bytes())
            x, y = (m.tile(row, column)[:a.shape[0] - i, :a.shape[1] - j] for m in (a, b))
            t["tiles"] += 1
            t["pixels"] += x.size
            t["changed"] += int(np.count_nonzero(x != y))
            t["maximum"] = max(t["maximum"], int(np.abs(x.astype(np.int16) - y).max()))
            t["coverage_changes"] += int(np.count_nonzero((x == 0) != (y == 0)))
    if not totals["ink"]["tiles"]:
        raise ValueError("No completed tiles")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.reference, args.candidate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
