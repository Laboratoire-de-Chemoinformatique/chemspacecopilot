# Connect a client to ChemSpace Explorer

Codex, ChatGPT, Claude and MedChAImist act as clients. ChemSpace Copilot is the MCP server. It owns each dataset, map, saved selection and export. A client that has access to the same workspace, session and run can reopen a selection by reference. The Explorer instance that runs inside each local client may be a separate process.

| Client | How it calls ChemSpace | Verification |
| --- | --- | --- |
| Codex | Install the ChemSpace plugin and connect over local stdio. | Codex reopened the selection saved by Claude Code, compared it with the whole map and exported the original CSV and SDF from a different working directory. |
| Claude Code | Install the ChemSpace plugin and connect over local stdio. | Claude Code 2.1.337 imported the bundled dataset, opened its map and saved N7 using its installed plugin. A scripted loopback model supplied the tool choices. |
| MedChAImist | Add ChemSpace in **Settings → MCP servers**. Select `explorer-readonly` for reading, or `explorer` to save and export. | Its native MCP client retrieved the same N7 saved in Claude Code and read by Codex. Its workbench displayed a map, two original stereoisomers and three assays across a restart. The cloud check covers the 0.5.3 release and upstream main. |
| ChatGPT web and Claude web | Register a reachable HTTPS MCP endpoint as an app or custom connector, with access enabled for the user’s account/workspace. | Local Streamable HTTP and authorization checks passed. Actual signed-in web connections and the institution’s identity provider remain deployment checks. |
| Claude Desktop | Configure local stdio or use the unsigned development bundle. | The bundle validator and fresh stdio sessions passed. Native macOS Desktop installation and signing remain release checks. |
| Agno and LangGraph | Connect their MCP clients to the same Explorer server. | Agno reopened the saved run. The LangGraph recipe restored the run and selection references from a SQLite checkpoint. |

For the N7 example, verify two original stereoisomers A/A1 and B/B1, and three observations r01 (= 10 nM), r02 (< 10 nM) and r03 (= 20 nM). The selection reference and membership checksum identify the result across clients. The source checkout includes local setup in `plugins/chemspace-copilot/README.md` and `examples/medchaimist/README.md`. The remote setup is in `examples/mcp/chatgpt_remote.md`. [MedChAImist source](https://github.com/AxelRolov/MedChAImist/tree/main) · [ChatGPT developer mode](https://platform.openai.com/docs/guides/developer-mode) · [Claude custom connectors](https://support.claude.com/en/articles/11175166-getting-started-with-custom-connectors-using-remote-mcp)

## Local restore drill

Stop writers to the local Explorer workspace before making a filesystem backup. Restore a complete copy to a new directory. Set `CHEMSPACE_WORKSPACE` to that directory and keep the original session ID. Reopen the saved selection, compare its membership checksum and export the structures and observations. This tests a cold, single-workspace restore. Database, live multi-writer and object-store backups require their own restore checks.

The installed-package smoke test runs the drill using a disposable example. It makes the original storage path unavailable before trying the restored copy. Run it with the Python environment that contains the standalone wheel and RDKit.

```sh
python packaging/explorer/smoke_install.py --command chemspace-explorer
```
