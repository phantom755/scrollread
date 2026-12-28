import json

import numpy as np
import pytest

from scrollread.compare import compare
from scrollread.maps import Map


def pair(tmp_path):
    x, y = tmp_path / "base", tmp_path / "trial"
    for root in [x, y]:
        root.mkdir()
        info = {"scroll": "example"}
        if root == y:
            info["directml"] = {"views": 1, "adapter": 0}
        (root / "about.json").write_text(json.dumps(info))
        for key in ("ink", "papyrus"):
            grid = Map(root / "w001" / key, shape=(2, 3), edge=2, about={"surface": "w001"})
            for col in (0, 1):
                grid.write(0, col, np.ones((2, 2), dtype="u1"))
    return x, y


def test_decoded_values_and_edge_padding(tmp_path):
    x, y = pair(tmp_path)
    assert compare(x, y)["ink"]["encoded_identical"] == 2
    Map(y / "w001/ink").write(0, 1, np.array([[0, 9], [255, 7]], dtype="u1"))
    report = compare(x, y)
    assert report["papyrus"]["changed"] == 0
    assert report["ink"] == dict(tiles=2, pixels=6, encoded_identical=1, changed=2, maximum=254, coverage_changes=1)


def test_different_or_unfinished_inputs(tmp_path):
    x, y = pair(tmp_path)
    tmp = y / "w001/ink/0.0.part"
    tmp.touch()
    with pytest.raises(ValueError, match="Unfinished"):
        compare(x, y)
    tmp.unlink()
    (x / "w001/ink/0.1").unlink()
    with pytest.raises(ValueError, match="tile sets"):
        compare(x, y)
    (x / "about.json").write_text('{"scroll":"other"}')
    with pytest.raises(ValueError, match="configurations"):
        compare(x, y)
