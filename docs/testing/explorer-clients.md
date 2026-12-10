# Explorer client compatibility

The same saved selection can be reopened by several clients. A useful cross-client check starts with node N7 of the bundled example. The source contains the two stereoisomers A/A1 and B/B1. Its three observations are r01 (= 10 nM), r02 (< 10 nM) and r03 (= 20 nM). Verify the complete selection reference and membership checksum in addition to those visible records.

## Cloud verification on 10 December 2026

| Client | Verified path | Boundary |
| --- | --- | --- |
| Standalone CPU Explorer | An installed Python 3.12 wheel imports the fixture, saves N7 and exports SDF and CSV. RDKit reads back the stereochemistry and custom structure properties. | The standalone command has its own package. The full installation provides the MCP server. |
| Codex | The installed native plugin imports the source records, opens the map and saves N7 through the Codex app-server. A separate MedChAImist process reopens the result. | Verified on Linux with a fresh client profile. A model-directed user session is a separate release check. |
| Claude Code | The installed native plugin connects to the MCP server and discovers the Explorer and read-only profiles. | The Claude Code → Codex model-directed handoff still needs a signed-in walkthrough. |
| MedChAImist 0.5.3 | The native MCP loader reopens N7. The local import creates a native workbench scatter plot, original structure and assay tables, and a provenance table. Chromium displayed the saved artifacts after a full host restart. Its upload reader reopened the exported SDF and CSV. | Each plot point is one saved map cell. A host table previews up to 50 records. The chemist can export the full selection or page through its rows. |
| Agno | The native session helper restores a saved run. An external Agno MCP client reopens N7 using the read-only profile and verifies the original records. | Routing quality, token use and live model performance still need model-directed benchmarks. |
| Claude Desktop development bundle | Anthropic’s bundle validator accepts the local unsigned development package. Two fresh stdio sessions reopen N7. | Installing the bundle in the macOS Desktop app and signing a release are open gates. |
| Hosted clients | A private HTTP upstream accepts an authorized read-only request and rejects an unauthenticated request. | Hosted ChatGPT or Claude sign-in, public TLS and shared laboratory identity require verification on the intended deployment. |

The MedChAImist workflow checks the pinned release source and the current main branch independently and records both revisions. Integration commands live in the source checkout under `examples/medchaimist`, `examples/agno` and `examples/desktop`. The native client installation instructions live in `plugins/chemspace-copilot/README.md`. [Tested MedChAImist release](https://github.com/AxelRolov/MedChAImist/releases/tag/v0.5.3)

## Local restore drill

Stop writers to the local Explorer workspace before making a filesystem backup. Restore a complete copy to a new directory. Set `CHEMSPACE_WORKSPACE` to that directory and keep the original session ID. Reopen the saved selection, compare its membership checksum and export the structures and observations. This tests a cold, single-workspace restore. Database, live multi-writer and object-store backups require their own restore checks.

The installed-package smoke test runs the drill using a disposable example. It makes the original storage path unavailable before trying the restored copy. Run it with the Python environment that contains the standalone wheel and RDKit.

```sh
python packaging/explorer/smoke_install.py --command chemspace-explorer
```
