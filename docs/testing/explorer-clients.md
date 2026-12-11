# Explorer client compatibility

The same saved selection can be reopened by several clients. A useful cross-client check starts with node N7 of the bundled example. The source contains the two stereoisomers A/A1 and B/B1. Its three observations are r01 (= 10 nM), r02 (< 10 nM) and r03 (= 20 nM). Verify the complete selection reference and membership checksum in addition to those visible records.

## Cloud verification, 10–11 December 2026

| Client | Verified path | Boundary |
| --- | --- | --- |
| Standalone CPU Explorer | An installed Python 3.12 wheel imports the fixture, saves N7 and exports SDF and CSV. RDKit reads back the stereochemistry and custom structure properties. | The standalone command has its own package. The full installation provides the MCP server. |
| Codex | The installed native plugin imports the source records, opens the map, saves N7, calls the MedChAImist property action and reads the accepted result. A separate MedChAImist process can also reopen the original selection. | Verified on Linux with a fresh client profile. A model-directed user session is a separate release check. |
| Claude Code | Claude Code 2.1.337 installs the native plugin. It discovers `explorer_analyze_properties` in the Explorer profile and only read operations in the read-only profile. | The Claude Code → Codex model-directed handoff still needs a signed-in walkthrough. |
| MedChAImist 0.5.3 | ChemSpace calls the installed provider CLI on the exact original structures selected in Explorer. The analysis and its versioned source references reopen from a fresh ChemSpace process, with the provider offline. | Supports the local `mol_properties` calculation for up to 100 selected structure records per call. |
| Optional MedChAImist workbench export | Its native MCP loader, plot and tables can independently reopen N7. Chromium verified the records across a host restart. | Workbench configuration is needed only for this optional export. |
| Agno | The native session helper restores a saved run. Agno uses the shared MCP action to calculate properties, and its read-only client reopens the exact saved analysis and original records. | Routing quality, token use and live model performance still need model-directed benchmarks. |
| Claude Desktop development bundle | Anthropic’s bundle validator accepts the local unsigned development package. Two fresh stdio sessions reopen N7. | Installing the bundle in the macOS Desktop app and signing a release are open gates. |
| Hosted clients | A private HTTP upstream accepts an authorized read-only request and rejects an unauthenticated request. | Hosted ChatGPT or Claude sign-in, public TLS and shared laboratory identity require verification on the intended deployment. |

The MedChAImist workflow checks the pinned release and the current main branch independently and records both revisions. Integration commands live in the source checkout under `examples/medchaimist`, `examples/agno` and `examples/desktop`. The native client installation instructions live in `plugins/chemspace-copilot/README.md`. [Tested MedChAImist release](https://github.com/AxelRolov/MedChAImist/releases/tag/v0.5.3)

## Local restore drill

Stop writers to the local Explorer workspace before making a filesystem backup. Restore a complete copy to a new directory. Set `CHEMSPACE_WORKSPACE` to that directory and keep the original session ID. Reopen the saved selection, compare its membership checksum and export the structures and observations. This tests a cold, single-workspace restore. Database, live multi-writer and object-store backups require their own restore checks.

The installed-package smoke test runs the drill using a disposable example. It makes the original storage path unavailable before trying the restored copy. Run it with the Python environment that contains the standalone wheel and RDKit.

```sh
python packaging/explorer/smoke_install.py --command chemspace-explorer
```
