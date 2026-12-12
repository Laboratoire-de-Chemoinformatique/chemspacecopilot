"""Local Claude Messages fixture for a lab's renamed registry and assay tables."""

import re

from .claude_plugin_probe import PREFIX, REPO, _SelectionTurn

REGISTRY = """Lot,Lab key,Registry note,Structure
A1,A,first stereoisomer,C[C@H](O)C(=O)O
B1,B,second stereoisomer,C[C@@H](O)C(=O)O
C1,C,outside selection,CCO
"""
ASSAY_HEADER = "Lot,Qualifier,Endpoint,Lab key,Result,Reading ID,Units,Operator note,Run\n"
ASSAY_ROWS = (
    'A1,=,IC50,A,0.010,lab-01,µM,"plate 1, repeat",lab-run\n',
    "C1,=,IC50,C,5,lab-control,nM,control row,lab-run\n",
    "A1,<,IC50,A,12.50,lab-02,nM,below threshold,lab-run\n",
    "B1,>,IC50,B,0.020,lab-03,µM,upper range,lab-run\n",
)
MAPPING = {
    "registry": {"compound_id": "Lab key", "batch_id": "Lot", "smiles": "Structure"},
    "assays": {
        "observation_id": "Reading ID",
        "compound_id": "Lab key",
        "batch_id": "Lot",
        "assay_id": "Run",
        "endpoint": "Endpoint",
        "relation": "Qualifier",
        "value": "Result",
        "unit": "Units",
    },
}
MEASUREMENTS = [
    ("lab-01", "=", "0.010", "µM"),
    ("lab-control", "=", "5", "nM"),
    ("lab-02", "<", "12.50", "nM"),
    ("lab-03", ">", "0.020", "µM"),
]


def measurements(rows):
    return [(r["observation_id"], r["relation"], r["value"], r["unit"]) for r in rows]


class MappedLabTurn(_SelectionTurn):
    def __init__(self):
        super().__init__(None, share=True, include_exports=True)
        self.operations.insert(0, "preview_import")
        self.confirmed = False
        sdf = REPO / "src/cs_copilot/examples/explorer_v1/structures.sdf"
        self.inputs = {
            "registry_csv": {"text": REGISTRY},
            "assays_csv": {"text": ASSAY_HEADER + "".join(ASSAY_ROWS)},
            "structures_sdf": {"text": sdf.read_text(encoding="utf-8")},
        }

    def prompt(self):
        return (
            "Preview my lab registry and assays. Lab key identifies compounds, Lot identifies "
            "batches, Reading ID identifies observations, and Run identifies assays. Check "
            "the headers, qualifiers and original units. Show the preview before importing.\n\n"
            + "\n\n".join(f"{key}\n{value['text']}" for key, value in self.inputs.items())
        )

    def next_block(self, body):
        block = super().next_block(body)
        if not self.confirmed and block.get("name") == PREFIX + "import_dataset":
            preview = self.results["preview_import"]
            columns = [
                f"{source} → {field}"
                for mapping in preview["effective_mapping"].values()
                for field, source in mapping.items()
            ]
            values = [
                f"{obs}: {relation}{value} {unit}"
                for obs, relation, value, unit in measurements(preview["sample"]["observations"])
            ]
            return {"type": "text", "text": "\n".join(columns + values)}
        return block

    def follow_up(self, reply):
        assert not self.error, self.error
        assert list(self.results) == ["preview_import"]
        for item in (
            "Lab key → compound_id",
            "Reading ID → observation_id",
            "lab-01: =0.010 µM",
            "lab-02: <12.50 nM",
        ):
            assert item in reply
        self.confirmed = True
        return (
            "Confirmed. Import the exact preview, select compounds A and B on the map, "
            "and share that selection with permission to export CSV and SDF. Return the link."
        )

    def arguments(self, op):
        if op == "preview_import":
            return {**self.inputs, "column_mapping": MAPPING}
        if op == "import_dataset":
            preview = self.results["preview_import"]
            assert preview["ready"] and preview["issues"] == []
            assert preview["headers"] == {
                "registry": REGISTRY.splitlines()[0].split(","),
                "assays": ASSAY_HEADER.rstrip().split(","),
            }
            assert preview["effective_mapping"] == MAPPING
            compound = preview["sample"]["compounds"][0]
            assert (compound["compound_id"], compound["batch_id"], compound["smiles"]) == (
                "A",
                "A1",
                "C[C@H](O)C(=O)O",
            )
            rows = preview["sample"]["observations"]
            assert measurements(rows) == MEASUREMENTS[: len(rows)]
            assert any(row["relation"] == "<" for row in rows)
            assert "Operator note" not in rows[0]
            assert re.fullmatch(r"[0-9a-f]{64}", preview["preview_sha256"])
            return {
                **self.inputs,
                "column_mapping": preview["effective_mapping"],
                "expected_preview_sha256": preview["preview_sha256"],
            }
        if op == "open_map":
            imported = self.results["import_dataset"]
            assert imported["preview_sha256"] == self.results["preview_import"]["preview_sha256"]
            assert imported["effective_mapping"] == MAPPING
        if op == "save_selection":
            mapped = self.results["open_map"]
            assert mapped["method"]["name"] == "rdkit-descriptor-grid/v1"
            return {"map_ref": mapped["map_ref"], "compounds": ["A", "B"]}
        return super().arguments(op)
