"""A fitted projection derives source-keyed assignments from a real, previously saved GTM."""

import asyncio
import io
import json

import numpy as np
import pytest
from rdkit import Chem

from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.service import export_selection, import_dataset, open_map, save_selection
from cs_copilot.mcp.context import MCPAgentContext
from cs_copilot.mcp.tool_adapter import build_tool
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.storage import S3
from cs_copilot.tools.chemography import explorer_projection, gtm_operations
from cs_copilot.workflows import RunContext


def call(ctx, name, **args):
    spec = next(s for s in all_specs("gtm-analysis") if s.mcp_name == name)
    return asyncio.run(build_tool(spec, spec.toolkit_factory(), ctx)(**args))


@pytest.fixture
def model_run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path))
    ctx = MCPAgentContext()
    old_prefix = S3.current_prefix()
    ctx.run_context = RunContext.create(
        "mcp-session", session_id="fit-demo", session_state=ctx.session_state
    )
    ctx.session_state["mcp_profile"] = "gtm-analysis"
    try:
        yield ctx
    finally:
        S3.set_session_prefix(old_prefix)


def test_project_previously_saved_genuine_gtm_with_original_batch_ids(model_run, monkeypatch):
    ctx = model_run
    run = ctx.run_context
    monkeypatch.setattr(
        gtm_operations,
        "gtm_param_grid",
        lambda *_, **__: {
            "nodes": [2],
            "basis_functions": [2],
            "basis_width_factor": [1.0],
            "regularization_coefficient": [1.0],
        },
    )
    path = run.layout.artifact_rel_path("inputs/train.csv")
    with S3.open(path, "w") as handle:
        handle.write("smiles\nCCCO\nCCCN\nc1ccccc1\nCCOC\nCC(=O)O\nCOC\n")
    run.register_artifact(
        "inputs/train.csv", artifact_type="source_dataset", mime_type="text/csv", trust="external"
    )
    names = {"dataset_name": "training", "gtm_name": "four_nodes"}
    optimized = call(
        ctx,
        "gtm_optimization",
        df_csv_path=path,
        smiles_column="smiles",
        descriptor_type="morgan",
        **names,
    )
    assert optimized["status"] == "success", optimized.get("error")
    saved = call(ctx, "gtm_save_model_and_data", **names)
    assert saved["status"] == "success", saved.get("error")
    model = next(r for r in run.run.artifacts.values() if r.artifact_type == "gtm_model_path")
    model_ref = f"cscopilot://runs/{run.layout.run_id}/artifacts/{model.artifact_id}"
    registry = (
        b"compound_id,batch_id,smiles,morgan_fingerprint\n"
        b"001,NA,C[C@H](O)C(=O)O,bogus\n001,A2,C[C@@H](O)C(=O)O,bogus\n"
        b"NA,00,CCO,bogus\nD,D1,invalid!,bogus\n"
    )
    assays = (
        b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\n"
        b"r01,001,NA,t,e,=,10,nM\nr02,001,A2,t,e,<,10,nM\n"
    )
    dataset = import_dataset(run, registry, assays)
    # The new process has no session-model object; only the registered model bytes survive.
    fresh = MCPAgentContext()
    fresh.run_context = RunContext.resume(run.layout.run_id, session_id=run.layout.session_id)
    fresh.session_state["mcp_profile"] = "gtm-analysis"
    fresh.run_context.bind_session_state(fresh.session_state)
    inputs = {"model_ref": model_ref, "dataset_ref": dataset["dataset_ref"]}
    result = call(fresh, "gtm_project_explorer_dataset", **inputs)
    assert result["status"] == "success", result.get("error")
    projection = result["data"]["projection_ref"]
    store = ExplorerStore(fresh.run_context)
    doc = json.loads(store.read(projection))
    assert store.describe(projection)["parents"] == [dataset["dataset_ref"], model_ref]
    assert (
        doc["model_sha256"] == model.sha256
        and doc["source_snapshot_sha256"] == dataset["snapshot_sha256"]
    )
    assert [(p["compound_id"], p["batch_id"]) for p in doc["assignments"]] == [
        ("001", "NA"),
        ("001", "A2"),
        ("NA", "00"),
    ]
    assert doc["assignments"][0]["node_id"] == doc["assignments"][1]["node_id"]
    assert doc["exclusions"] == [{"compound_id": "D", "batch_id": "D1", "reason": "invalid_smiles"}]
    assert [(n["x"], n["y"]) for n in doc["nodes"]] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert sum(n["density"] for n in doc["nodes"]) == pytest.approx(3)
    reopened_map = open_map(fresh.run_context, dataset["dataset_ref"], projection_ref=projection)
    assert reopened_map["grid"] == [["N1", "N3"], ["N2", "N4"]]
    assert reopened_map["projection_ref"] == projection
    selected = save_selection(fresh.run_context, reopened_map["map_ref"], compounds=["001"])
    exported = export_selection(fresh.run_context, selected["selection_ref"])
    assert exported["counts"] == {
        "source_compounds": 1,
        "structure_records": 2,
        "assay_observations": 2,
    }
    molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(store.read(exported["sdf_ref"]))))
    assert [m.GetProp("batch_id") for m in molecules] == ["NA", "A2"]
    assert Chem.MolToSmiles(molecules[0]) != Chem.MolToSmiles(molecules[1])
    assert (
        call(fresh, "gtm_project_explorer_dataset", **inputs)["data"]["projection_ref"]
        == projection
    )


def test_fitted_projection_rejects_source_pickle_before_opening(model_run, monkeypatch):
    run = model_run.run_context
    path = run.layout.artifact_rel_path("inputs/upload.pkl.gz")
    with S3.open(path, "wb") as handle:
        handle.write(b"an uploaded file")
    record = run.register_artifact(
        "inputs/upload.pkl.gz",
        artifact_type="gtm_model_path",
        mime_type="application/gzip",
        trust="external",
    )
    monkeypatch.setattr(
        gtm_operations,
        "_load_trusted_gtm_stream",
        lambda *args: pytest.fail("attempted to decode upload"),
    )
    result = call(
        model_run,
        "gtm_project_explorer_dataset",
        dataset_ref="invalid",
        model_ref=f"cscopilot://runs/{run.layout.run_id}/artifacts/{record.artifact_id}",
    )
    assert result["status"] == "error"
    assert "registered internal" in result["error"]["message"]


def test_ties_use_lowest_numeric_native_node_without_rounding():
    almost = np.nextafter(0.5, 1.0)
    rows = [("A", "A1"), ("B", "B1")]
    assignments, mass = explorer_projection._assignment_statistics(
        [[0.0, 0.5, 0.5, 0.0], [0.0, 1.0 - almost, almost, 0.0]], rows, 4
    )
    assert [r["node_id"] for r in assignments] == [2, 3]
    assert mass.sum() == pytest.approx(2)


@pytest.mark.parametrize(
    "weights",
    [
        [0.0, 0.0, 0.0, 0.0],
        [-1.0, 2.0, 0.0, 0.0],
        [float("nan"), 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ],
)
def test_invalid_responsibilities_are_rejected(weights):
    with pytest.raises(ValueError, match="probabilities"):
        explorer_projection._assignment_statistics([weights], [("A", "B")], 4)


def test_new_producer_is_available_only_in_gtm_analysis_profile():
    from cs_copilot.capabilities import profiles_for_tool

    assert profiles_for_tool("gtm_project_explorer_dataset") == ("gtm-analysis",)


def test_fitted_descriptor_signature_dimensions_and_grid_are_verified():
    import torch

    model = gtm_operations.GTM(
        num_nodes=4,
        num_basis_functions=4,
        basis_width=1.0,
        reg_coeff=1.0,
        standardize=False,
        device="cpu",
    )
    with pytest.raises(ValueError, match="descriptor profile"):
        explorer_projection._validate_fitted_model(model)
    model.chemspace_descriptor_profile = explorer_projection.morgan_profile()
    model.weights = torch.ones((5, 3), dtype=torch.double)
    with pytest.raises(ValueError, match="feature dimensions"):
        explorer_projection._validate_fitted_model(model)
    model.weights = torch.ones((5, 1024), dtype=torch.double)
    model.nodes = model.nodes[[0, 2, 1, 3]]
    with pytest.raises(ValueError, match="axis ordering"):
        explorer_projection._validate_fitted_model(model)
