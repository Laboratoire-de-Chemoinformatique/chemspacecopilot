"""The portable Explorer binds native fitted grid evidence to original registered records."""

import copy
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from cs_copilot.commands import main
from cs_copilot.execution.tracing import _bind_tool_span
from cs_copilot.explorer import projection, service
from cs_copilot.explorer.artifacts import ExplorerStore, explorer_registration
from cs_copilot.mcp.facades.explorer import ExplorerFacade
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


@contextmanager
def invocation(run, tool):
    span = f"test-{tool}"
    trace = {"span_id": span, "tool_name": tool}
    run.append_event("tool_progress", {**trace, "stage": "started"})
    try:
        with (
            _bind_tool_span(trace),
            explorer_registration(tool_name=tool, task_id=None, span_id=span),
        ):
            yield
    except Exception:
        run.append_event("tool_progress", {**trace, "stage": "failed"})
        raise
    else:
        run.append_event("tool_progress", {**trace, "stage": "result_accepted"})
        run.append_event("tool_progress", {**trace, "stage": "completed"})


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "data"))
    monkeypatch.setenv("SESSION_ID", "fit-test")
    run = RunContext.create("mcp-session", session_id="fit-test")
    imported = service.import_dataset(
        run,
        b"compound_id,batch_id,smiles\n001,01,CCO\n001,02,CCO\n003,03,CCC\n004,04,invalid_structure\n",
        b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\no1,001,02,test,IC50,<,10,nM\n",
    )
    with S3.scoped_session_prefix("sessions/fit-test"):
        with S3.open(run.layout.artifact_rel_path("fit/m.pkl.gz"), "wb") as handle:
            handle.write(b"opaque model bytes; CPU must never decode them")
        with invocation(run, "gtm_save_model_and_data"):
            model = run.register_artifact(
                "fit/m.pkl.gz",
                artifact_type="gtm_model_path",
                mime_type="application/gzip",
                producer_tool="gtm_save_model_and_data",
                provenance={
                    "registration": "automatic",
                    "invocation_span_id": "test-gtm_save_model_and_data",
                },
            )
    model_ref = f"cscopilot://runs/{run.layout.run_id}/artifacts/{model.artifact_id}"
    profile = {
        "schema_version": 1,
        "descriptor_type": "morgan",
        "descriptor_column": "morgan_fingerprint",
        "fingerprint": "Morgan count",
        "radius": 2,
        "n_features": 1024,
        "standardization": "chemspace-standardize/v1",
        "remove_stereochemistry": True,
        "rdkit_version": "2025.9.1",
    }
    doc = {
        "schema_version": 1,
        "dataset_ref": imported["dataset_ref"],
        "source_snapshot_sha256": imported["snapshot_sha256"],
        "model_ref": model_ref,
        "model_sha256": model.sha256,
        "method": {
            "name": "fitted-gtm/v1",
            "descriptor_type": "morgan",
            "descriptor_column": "morgan_fingerprint",
            "chemographykit_version": "2.0",
            "assignment_rule": "max_responsibility_lowest_node_id",
            "origin": "lower-left",
            "x": "GTM grid x",
            "y": "GTM grid y",
            "descriptor_profile": profile,
        },
        "nodes": [
            {"node_id": i + 1, "x": i // 2 + 1, "y": i % 2 + 1, "density": density}
            for i, density in enumerate((0.1, 0.3, 1.4, 0.2))
        ],
        "assignments": [
            {"compound_id": "001", "batch_id": batch, "node_id": 3} for batch in ("01", "02")
        ],
        "exclusions": [
            {"compound_id": "003", "batch_id": "03", "reason": "descriptor_failed"},
            {"compound_id": "004", "batch_id": "04", "reason": "invalid_smiles"},
        ],
    }
    return run, doc


def publish(run, doc):
    with invocation(run, projection.PRODUCER):
        return projection.publish_projection(run, doc["dataset_ref"], doc["model_ref"], doc)


def test_fitted_source_assignments_reopen_through_cli_and_facade_and_export(case, capsys, tmp_path):
    run, doc = case
    ref = publish(run, doc)
    store = ExplorerStore(run)
    assert store.describe(ref)["parents"] == [doc["dataset_ref"], doc["model_ref"]]
    main(
        [
            "explorer",
            "map",
            "--dataset",
            doc["dataset_ref"],
            "--projection",
            ref,
            "--html",
            str(tmp_path / "fitted.html"),
        ]
    )
    mapped = json.loads(capsys.readouterr().out)
    assert mapped["grid"] == [["N1", "N3"], ["N2", "N4"]]
    assert mapped["node_counts"]["N3"] == 1 and mapped["node_density"]["N3"] == 1.4
    assert store.describe(mapped["map_ref"])["parents"] == [
        doc["dataset_ref"],
        ref,
        mapped["figure_ref"],
        mapped["view_ref"],
    ]
    assert store.describe(mapped["figure_ref"])["parents"] == [doc["dataset_ref"], ref]
    assert "GTM" in (tmp_path / "fitted.html").read_text()
    agent = SimpleNamespace(run_context=run, session_state={})
    assert (
        ExplorerFacade().open_map(doc["dataset_ref"], ref, agent=agent)["map_ref"]
        == mapped["map_ref"]
    )
    saved = service.save_selection(run, mapped["map_ref"], nodes=["N3"])
    assert [r["batch_id"] for r in saved["compounds"]] == ["01", "02"]
    assert saved["counts"] == {
        "structure_records": 2,
        "source_compounds": 1,
        "assay_observations": 1,
    }
    assert saved["map_summary"]["x"]["ticks"] == ["1", "2"]
    assert (
        service.get_selection(run, saved["selection_ref"])["membership_sha256"]
        == saved["membership_sha256"]
    )
    manifest = service.export_selection(run, saved["selection_ref"])
    assert manifest["projection_ref"] == ref and manifest["model_sha256"] == doc["model_sha256"]
    assert (
        manifest["population_accounting"]["projection_only_exclusions"]["counts"][
            "structure_records"
        ]
        == 1
    )
    assert b"o1,001,02,test,IC50,<,10,nM" in store.read(manifest["csv_ref"])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["nodes"][0].update(x=2),
        lambda d: d["nodes"][0].update(density=float("nan")),
        lambda d: d["nodes"][0].update(density=0.7),
        lambda d: d["nodes"][0].update(x=float("inf")),
        lambda d: d["nodes"].pop(),
        lambda d: d["assignments"].append(d["assignments"][0]),
        lambda d: d["assignments"][0].update(compound_id="1"),
        lambda d: d["assignments"][0].update(node_id=5),
        lambda d: d["exclusions"].pop(),
        lambda d: d["exclusions"][-1].update(reason="other"),
        lambda d: d["method"].update(assignment_rule="unverified"),
        lambda d: d["method"]["descriptor_profile"].update(n_features=100),
        lambda d: d.update(model_sha256="a" * 64),
        lambda d: d.update(source_snapshot_sha256="a" * 64),
    ],
)
def test_projection_rejects_mismatched_or_incomplete_geometry(case, change):
    run, doc = case
    dataset = projection.verified_dataset(run, doc["dataset_ref"])
    invalid = copy.deepcopy(doc)
    change(invalid)
    with pytest.raises(ValueError):
        projection.validate_projection(
            invalid, dataset, dataset_ref=doc["dataset_ref"], model_sha256=doc["model_sha256"]
        )


def test_reject_untrusted_projection_and_mutated_source_bytes(case):
    run, doc = case
    store = ExplorerStore(run)
    forged = store.put(
        projection.KIND,
        service._json(doc),
        mime_type="application/json",
        parents=(doc["dataset_ref"],),
    )
    with pytest.raises(ValueError, match="registered internal"):
        service.open_map(run, doc["dataset_ref"], forged)
    ref = publish(run, doc)
    dataset = projection.verified_dataset(run, doc["dataset_ref"])
    rid = dataset["source_refs"]["registry.csv"].rsplit("/", 1)[-1]
    with S3.scoped_session_prefix("sessions/fit-test"):
        with S3.open(
            run.layout.artifact_rel_path(run.run.artifacts[rid].relative_path), "wb"
        ) as handle:
            handle.write(b"changed")
    with pytest.raises(ArtifactIntegrityError):
        service.open_map(run, doc["dataset_ref"], ref)


def test_large_fitted_grid_keeps_whole_geometry_in_artifact_and_bounds_summary(case):
    run, doc = case
    side = 20
    doc["nodes"] = [
        {"node_id": i + 1, "x": i // side + 1, "y": i % side + 1, "density": 2 / side**2}
        for i in range(side**2)
    ]
    ref = publish(run, doc)
    mapped = service.open_map(run, doc["dataset_ref"], ref)
    assert mapped["grid_shape"] == [side, side] and mapped["geometry_in_map_ref"]
    assert "grid" not in mapped and "node_counts" not in mapped
    summary = service.inspect_view(run, mapped["map_ref"], nodes=["N3"])["map_summary"]
    assert summary["cell_preview"]["total_cells"] == 400 and not summary["cell_preview"]["complete"]
    assert len(summary["cells"]) == 256 and summary["cells"][0]["node"] == "N3"


def test_unaccepted_projection_is_unavailable_until_the_producer_returns(case):
    run, doc = case
    with invocation(run, projection.PRODUCER):
        ref = projection.publish_projection(run, doc["dataset_ref"], doc["model_ref"], doc)
        with pytest.raises(ValueError, match="has not been accepted"):
            service.open_map(run, doc["dataset_ref"], ref)
    assert service.open_map(run, doc["dataset_ref"], ref)["projection_ref"] == ref


def test_fitted_model_mutation_and_cross_run_references_are_rejected(case):
    run, doc = case
    ref = publish(run, doc)
    with pytest.raises(ValueError, match="current run"):
        projection.trusted_model_record(
            run, doc["model_ref"].replace(run.layout.run_id, "a-different-run")
        )
    record = projection.trusted_model_record(run, doc["model_ref"])
    with S3.scoped_session_prefix("sessions/fit-test"):
        with S3.open(run.layout.artifact_rel_path(record.relative_path), "wb") as handle:
            handle.write(b"changed model")
    with pytest.raises(ArtifactIntegrityError):
        service.open_map(run, doc["dataset_ref"], ref)


def test_map_cannot_relabel_original_membership_even_with_the_same_verified_parents(case):
    run, doc = case
    projection_ref = publish(run, doc)
    mapped = service.open_map(run, doc["dataset_ref"], projection_ref)
    store = ExplorerStore(run)
    altered = json.loads(store.read(mapped["map_ref"]))
    altered["points"][0]["node"] = "N1"
    ref = store.put(
        "explorer_map",
        service._json(altered),
        mime_type="application/json",
        parents=tuple(store.describe(mapped["map_ref"])["parents"]),
    )
    with pytest.raises(ValueError, match="geometry differs"):
        service.inspect_view(run, ref, nodes=["N1"])


def test_fitted_projection_uses_the_reviewed_mapping_and_rejects_the_other_interpretation(case):
    run, original = case
    dataset = projection.verified_dataset(run, original["dataset_ref"])
    store = ExplorerStore(run)
    files = [store.read(dataset["source_refs"][name]) for name in ("registry.csv", "assays.csv")]
    changed = service.import_dataset(
        run, *files, column_mapping={"assays": {"endpoint": "assay_id", "assay_id": "endpoint"}}
    )
    native = {
        **original,
        "dataset_ref": changed["dataset_ref"],
        "source_snapshot_sha256": changed["snapshot_sha256"],
    }
    projection_ref = publish(run, native)
    mapped = service.open_map(run, changed["dataset_ref"], projection_ref)
    assert service.inspect_view(run, mapped["map_ref"])["observations"][0]["endpoint"] == "test"
    with pytest.raises(ValueError, match="parents disagree"):
        service.open_map(run, original["dataset_ref"], projection_ref)


def test_compare_checks_fitted_lineage_once_and_prioritizes_both_sides_on_a_large_grid(
    case, monkeypatch
):
    run, doc = case
    side = 20
    doc["nodes"] = [
        {"node_id": i + 1, "x": i // side + 1, "y": i % side + 1, "density": 2 / side**2}
        for i in range(side**2)
    ]
    doc["assignments"][0]["node_id"] = 400
    projection_ref = publish(run, doc)
    mapped = service.open_map(run, doc["dataset_ref"], projection_ref)
    left = service.save_selection(run, mapped["map_ref"], nodes=["N400"])
    right = service.save_selection(run, mapped["map_ref"], nodes=["N3"])
    read = projection.read_projection
    calls = []

    def counted(run, ref, dataset_ref, dataset):
        calls.append(ref)
        return read(run, ref, dataset_ref, dataset)

    monkeypatch.setattr(projection, "read_projection", counted)
    summary = service.compare_selections(run, left["selection_ref"], right["selection_ref"])[
        "comparison_map"
    ]
    assert calls == [projection_ref]
    assert (summary["projection_ref"], summary["model_ref"], summary["model_sha256"]) == (
        projection_ref,
        doc["model_ref"],
        doc["model_sha256"],
    )
    assert summary["x"] == {"label": "GTM grid x", "ticks": [str(x + 1) for x in range(side)]}
    assert summary["grid_shape"] == [20, 20] and summary["scale_max"] == 1
    assert summary["cell_preview"] == {"total_cells": 400, "returned_cells": 256, "complete": False}
    assert [
        (c["node"], c["x"], c["y"], c["left_compounds"], c["right_compounds"], c["both_compounds"])
        for c in summary["cells"][:2]
    ] == [("N3", 0, 2, 0, 1, 0), ("N400", 19, 19, 1, 0, 0)]

    store = ExplorerStore(run)
    altered = json.loads(store.read(mapped["map_ref"]))
    altered["points"][0]["node"] = "N1"
    forged_map = store.put(
        "explorer_map",
        service._json(altered),
        mime_type="application/json",
        parents=tuple(store.describe(mapped["map_ref"])["parents"]),
    )
    selection = json.loads(store.read(left["selection_ref"]))
    selection["map_ref"] = forged_map
    forged = store.put(
        "explorer_selection",
        service._json(selection),
        mime_type="application/json",
        parents=(forged_map, selection["view_ref"]),
    )
    with pytest.raises(ValueError, match="geometry differs"):
        service.compare_selections(run, forged, forged)
    model = projection.trusted_model_record(run, doc["model_ref"])
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        with S3.open(run.layout.artifact_rel_path(model.relative_path), "wb") as out:
            out.write(b"changed model")
    with pytest.raises(ArtifactIntegrityError):
        service.compare_selections(run, left["selection_ref"], right["selection_ref"])


def test_region_resolves_corners_and_empty_nodes_beyond_fitted_map_preview(case):
    run, doc = case
    side = 20
    doc["nodes"] = [
        {"node_id": i + 1, "x": i // side + 1, "y": i % side + 1, "density": 2 / side**2}
        for i in range(side**2)
    ]
    doc["assignments"][0]["node_id"] = 399
    projection_ref = publish(run, doc)
    mp = service.open_map(run, doc["dataset_ref"], projection_ref)
    full = service.inspect_view(run, mp["map_ref"])
    shown = {cell["node"] for cell in full["map_summary"]["cells"]}
    assert "N380" not in shown and "N400" not in shown
    region = service.save_selection(run, mp["map_ref"], region=["N380", "N399"])
    assert region["region"] == ["N379", "N400"] and region["projection_ref"] == projection_ref
    assert region["region_bounds"] == [18, 18, 19, 19]
    assert region["region_corner_nodes"] == ["N379", "N399", "N380", "N400"]
    assert [r["batch_id"] for r in region["compounds"]] == ["01"]
    assert not region["observations"]
    store = ExplorerStore(run)
    selected = json.loads(store.read(region["selection_ref"]))
    assert selected["selector"] == {"nodes": ["N379", "N380", "N399", "N400"]}
    assert service.get_selection(run, region["selection_ref"])["region"] == region["region"]


def test_granted_comparison_checks_fitted_model_once_and_exposes_only_selected_node(
    case, monkeypatch
):
    from collections import Counter

    from cs_copilot.explorer.handoff import compare_local_handoffs, share_selection

    run, doc = case
    projection_ref = publish(run, doc)
    mapped = service.open_map(run, doc["dataset_ref"], projection_ref)
    left = service.save_selection(run, mapped["map_ref"], nodes=["N3"])
    right = service.save_selection(run, mapped["map_ref"], compounds=["001"])
    handles = [
        share_selection(run, selection["selection_ref"])["handoff_ref"]
        for selection in (left, right)
    ]

    checked = Counter()
    verify = RunContext.verify_artifact

    def counted(ctx, artifact_id):
        checked[artifact_id] += 1
        return verify(ctx, artifact_id)

    monkeypatch.setattr(RunContext, "verify_artifact", counted)
    result = compare_local_handoffs(*handles)
    model_id = doc["model_ref"].rsplit("/", 1)[1]
    assert checked[model_id] == 1
    assert all(times == 1 for times in checked.values())
    assert result["selection_nodes"]["nodes"] == [
        {
            "node": "N3",
            "left_compounds": 1,
            "right_compounds": 1,
            "both_compounds": 1,
            "union_compounds": 1,
        }
    ]
    assert result["source_compounds"]["both"]["count"] == 1
    assert result["structure_records"]["both"]["count"] == 2
    serialized = json.dumps(result)
    assert all(
        secret not in serialized
        for secret in (doc["model_ref"], projection_ref, "density", "N1", '"003"', '"004"')
    )
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        with S3.open(
            run.layout.artifact_rel_path(run.run.artifacts[model_id].relative_path), "wb"
        ) as stream:
            stream.write(b"changed")
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        compare_local_handoffs(*handles)
