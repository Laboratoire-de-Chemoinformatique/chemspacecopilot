"""Scientific association and failure handling of the local MedChAImist provider."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from cs_copilot.explorer import medchaimist as provider


def _record(compound="A", batch="1", smiles="CCO"):
    return {"compound_id": compound, "batch_id": batch, "smiles": smiles}


def _result(smiles, mw=46.1):
    return {
        "input_smiles": smiles,
        "mw": mw,
        "logp": 0.15,
        "hbd": 1,
        "hba": 1,
        "tpsa": 20.2,
        "rotatable_bonds": 0,
        "rings": 0,
        "aromatic_rings": 0,
        "qed": 0.407,
        "lipinski_violations": 0,
    }


def test_reordered_results_keep_source_batches_repetitions_and_alternative_smiles(monkeypatch):
    inputs = [_record(), _record("A", "2"), _record("B", "1", "OCC")]
    monkeypatch.setattr(provider, "_installation", lambda: (Path("/bin/medchaimist"), "0.5.3"))

    def call(executable, args):
        assert json.loads(args)["smiles_list"] == ["CCO", "OCC"]
        return {
            "summary": "Do not use free text for properties.",
            "results": [{**_result("OCC"), "future_descriptor": 42}, _result("CCO")],
            "errors": [],
        }

    monkeypatch.setattr(provider, "_run_provider", call)
    answer = provider.compute_mol_properties(inputs)
    assert answer["version"] == "0.5.3" and answer["operation"] == "mol_properties"
    assert [{k: r[k] for k in inputs[0]} for r in answer["records"]] == inputs
    assert all(r["mw"] == 46.1 and "future_descriptor" not in r for r in answer["records"])
    assert answer["units"]["mw"] == "Da" and answer["units"]["tpsa"] == "Å²"


@pytest.mark.parametrize(
    "payload",
    [
        {"results": [], "errors": []},
        {
            "results": [_result("CCO")],
            "errors": [{"input_smiles": "OCC", "error": "invalid_smiles"}],
        },
        {"results": [_result("CCO"), _result("CCO")], "errors": []},
        {"results": [_result("CCC")], "errors": []},
        {"results": [{"input_smiles": "CCO"}], "errors": []},
        {"results": [{**_result("CCO"), "hbd": True}], "errors": []},
        {"results": [{**_result("CCO"), "hba": -1}], "errors": []},
        {"results": [{**_result("CCO"), "qed": 3}], "errors": []},
        {"results": [_result("CCO", float("nan"))], "errors": []},
        {"results": [_result("CCO", 10**500)], "errors": []},
        {"results": [{**_result("CCO"), "aromatic_rings": 1}], "errors": []},
        {"results": [_result("CCO", "46.1")], "errors": []},
        {"summary": "MW = 46.1", "artifacts": []},
    ],
)
def test_incomplete_or_invalid_properties_are_never_reassociated(monkeypatch, payload):
    monkeypatch.setattr(provider, "_installation", lambda: (Path("provider"), "0.5.3"))
    monkeypatch.setattr(provider, "_run_provider", lambda *_: payload)
    with pytest.raises(ValueError):
        provider.compute_mol_properties([_record()])


@pytest.mark.parametrize(
    "records",
    [
        [],
        [_record(), _record()],
        [_record(smiles=" ")],
        [_record(smiles="C" * 25000)],
        [_record(str(i)) for i in range(provider.MAX_STRUCTURE_RECORDS + 1)],
    ],
)
def test_refuses_bad_ids_empty_or_oversized_selection_before_launch(records, monkeypatch):
    monkeypatch.setattr(provider, "_installation", lambda: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError):
        provider.compute_mol_properties(records)


def test_unknown_runner_version_and_missing_configured_runner_fail(tmp_path, monkeypatch):
    executable = tmp_path / "bin" / "medchaimist"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(executable.parent))
    monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="Cannot find MedChAImist"):
        provider.compute_mol_properties([_record()])
    monkeypatch.delenv("CHEMSPACE_MEDCHAIMIST")
    with pytest.raises(RuntimeError, match="version"):
        provider.compute_mol_properties([_record()])


@pytest.mark.parametrize("fault", ["timeout", "exit", "invalid", "error", "too_large"])
def test_subprocess_is_isolated_and_faults_fail_the_call(monkeypatch, tmp_path, fault):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("MCP_SERVERS_JSON", '{"unexpected": {}}')
    monkeypatch.setattr(provider, "_MAX_RESULT_BYTES", 64)

    def run(argv, *, cwd, env, stdin, stdout, stderr, timeout, check):
        assert argv == ["/local/medchaimist", "--json", "tool", "mol_properties", "--args", "{}"]
        assert cwd == env["XDG_DATA_HOME"] == env["XDG_CONFIG_HOME"]
        assert env["MCP_SERVERS_JSON"] == "{}" and "OPENAI_API_KEY" not in env
        assert timeout == provider._TIMEOUT_SECONDS
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, timeout)
        stdout.write(
            {"invalid": b"{", "error": b'{"error":"failed"}', "too_large": b" " * 65}.get(
                fault, b"{}"
            )
        )
        return subprocess.CompletedProcess(argv, 1 if fault == "exit" else 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises((ValueError, RuntimeError)):
        provider._run_provider(Path("/local/medchaimist"), "{}")


@pytest.mark.skipif(
    not os.getenv("CHEMSPACE_MEDCHAIMIST"),
    reason="Set CHEMSPACE_MEDCHAIMIST to test against the real installed CLI",
)
def test_installed_cli_preserves_equivalent_forms_and_opposite_stereoisomers():
    inputs = [
        _record(),
        _record("A", "2"),
        _record("B", "1", "OCC"),
        _record("C", "1", "C[C@H](O)C(=O)O"),
        _record("D", "1", "C[C@@H](O)C(=O)O"),
    ]
    answer = provider.compute_mol_properties(inputs)
    assert answer["provider"] == "MedChAImist" and answer["version"]
    assert [{k: row[k] for k in inputs[0]} for row in answer["records"]] == inputs
    assert [r["mw"] for r in answer["records"]] == [46.1, 46.1, 46.1, 90.1, 90.1]
