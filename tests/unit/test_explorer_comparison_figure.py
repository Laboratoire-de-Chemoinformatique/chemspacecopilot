import io
import json
import os
import stat

import numpy as np
import pytest
from PIL import Image

from cs_copilot.commands import main
from cs_copilot.explorer.figure import comparison_figure, comparison_png


@pytest.mark.parametrize("maximum", [0, 9])
def test_comparison_figure_distinguishes_unshown_cells_and_empty_memberships(maximum):
    def group(left, right, both):
        return {
            key: {"count": count}
            for key, count in (("left_only", left), ("right_only", right), ("both", both))
        }

    comparison = {
        "origin": "lower-left",
        "method": "fitted-gtm/v1",
        "grid_shape": [2, 3],
        "x": {"label": "GTM x", "ticks": ["1", "2", "3"]},
        "y": {"label": "GTM y", "ticks": ["1", "2"]},
        "scale_max": maximum,
        "cells": [
            {"node": "n6", "x": 2, "y": 1, "left_compounds": 0, "right_compounds": 0},
            {"node": "n1", "x": 0, "y": 0, "left_compounds": 0, "right_compounds": maximum},
        ],
        "cell_preview": {"total_cells": 6, "returned_cells": 2, "complete": False},
    }
    result = {
        "comparison_map": comparison,
        "source_compounds": group(0, maximum, 0),
        "structure_records": group(0, maximum, 0),
        "observations": group(0, 2 * maximum, 0),
        "left_label": "Node n6",
        "right_label": "Compounds " + "Long sample name " * 20,
        "left_ref": "left",
        "right_ref": "right",
        "map_ref": "map",
        "left_membership_sha256": "a" * 64,
        "right_membership_sha256": "b" * 64,
    }
    header, left, right, scale, footer = comparison_figure(result).axes
    left_map, right_map = left.images[0], right.images[0]
    assert left_map.norm is right_map.norm and left_map.origin == right_map.origin == "lower"
    assert left_map.get_array()[0, 0] == 0 and right_map.get_array()[0, 0] == maximum
    assert np.ma.is_masked(right_map.get_array()[1, 0])
    assert right_map.get_array()[1, 2] == 0
    assert set(scale.get_yticks()) >= {0, maximum}
    assert left.get_title().splitlines() == ["Left   ·   0 compounds (empty)", "Node n6"]
    assert ("(empty)" in right.get_title()) == (maximum == 0)
    assert len(right.get_title().splitlines()) == 3 and right.get_title().endswith("…")
    assert left.get_xlabel() == "GTM x" and right.get_ylabel() == "GTM y"
    assert "fitted-gtm/v1" in header.texts[1].get_text()
    assert "2 of 6" in footer.texts[0].get_text() and "Gray" in footer.texts[0].get_text()
    assert footer.tables[0][3, 3].get_text().get_text() == str(2 * maximum)
    with Image.open(io.BytesIO(comparison_png(result))) as image:
        image.verify()
        assert json.loads(image.info["Description"])["right_membership_sha256"] == "b" * 64


def test_cli_writes_one_private_comparison_png_without_publishing(tmp_path, monkeypatch, capsys):
    root = tmp_path / "workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("SESSION_ID", "comparison-demo")

    def call(*args):
        main(["explorer", "--workspace", str(root), *args])
        return json.loads(capsys.readouterr().out)

    dataset = call("import", "--reference")
    mapped = call("map", "--dataset", dataset["dataset_ref"])
    left = call("save", "--map", mapped["map_ref"], "--node", "N7")["selection_ref"]
    right = call("save", "--map", mapped["map_ref"], "--compound", "A")["selection_ref"]
    args = ("compare", "--left", left, "--right", right)
    index = next(root.rglob("artifacts/index.json"))
    before = index.read_bytes()
    plain = call(*args)
    assert "downloaded" not in plain

    dest = tmp_path / "figures" / "comparison.png"
    result = call(*args, "--figure", str(dest))
    assert result.pop("downloaded") == {"figure": str(dest)}
    assert result == plain and index.read_bytes() == before
    with Image.open(dest) as image:
        assert image.format == "PNG"
        assert json.loads(image.info["Description"])["left_ref"] == left
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    dest.write_bytes(b"earlier output")
    with pytest.raises(SystemExit):
        call(*args, "--figure", str(dest))
    assert "exists" in capsys.readouterr().err.lower()
    assert dest.read_bytes() == b"earlier output"
    assert list(dest.parent.iterdir()) == [dest]
