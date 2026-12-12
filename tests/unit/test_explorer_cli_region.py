import json

import pytest

from cs_copilot.commands import main


def test_cli_rectangle_preserves_membership_and_original_values(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("SESSION_ID", "rectangle-demo")
    monkeypatch.setenv("USE_S3", "false")

    def call(*args):
        main(["explorer", *args])
        return json.loads(capsys.readouterr().out)

    dataset = call("import", "--reference")
    map_ref = call("map", "--dataset", dataset["dataset_ref"])["map_ref"]
    rectangle = ("--region", "N7", "N3")
    inspected = call("inspect", "--map", map_ref, *rectangle, "--limit", "2")
    assert inspected["region"] == ["N3", "N7"] and inspected["next_cursor"] == 2
    assert inspected["counts"] == {
        "source_compounds": 3,
        "structure_records": 3,
        "assay_observations": 4,
    }
    saved = call("save", "--map", map_ref, *rectangle, "--name", "Upper left")
    explicit = call(
        "save", "--map", map_ref, "--node", "N3", "--node", "N4", "--node", "N6", "--node", "N7"
    )
    reopened = call("get", "--selection", saved["selection_ref"])
    assert reopened["region"] == saved["region"] == ["N3", "N7"]
    assert reopened["membership_sha256"] == explicit["membership_sha256"]
    assert reopened["compounds"] == explicit["compounds"]
    assert [(r["compound_id"], r["batch_id"]) for r in reopened["compounds"]] == [
        ("A", "A1"),
        ("B", "B1"),
        ("C", "C1"),
    ]
    assert reopened["observations"] == explicit["observations"]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"])
        for r in reopened["observations"]
    ] == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
        ("r04", "=", "0.05", "µM"),
    ]
    assert "region" not in explicit
    with pytest.raises(SystemExit):
        call("inspect", "--map", map_ref, "--region", "N3", "missing")
    assert "Unknown region corner" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["inspect", "save"])
@pytest.mark.parametrize(
    "selector,error",
    [
        (["--region", "N3"], "expected 2 arguments"),
        (["--region", "N3", "N7", "--node", "N7"], "not allowed with argument"),
        (["--compound", "A", "--region", "N3", "N7"], "not allowed with argument"),
        (["--region", "N3", "N7", "--region", "N2", "N8"], "one rectangle"),
    ],
)
def test_cli_rejects_incomplete_or_ambiguous_regions(
    action, selector, error, tmp_path, monkeypatch, capsys
):
    workspace = tmp_path / "unused"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    with pytest.raises(SystemExit) as invalid:
        main(["explorer", action, "--map", "unused", *selector])
    assert invalid.value.code == 2
    assert error in capsys.readouterr().err
    assert not workspace.exists()
