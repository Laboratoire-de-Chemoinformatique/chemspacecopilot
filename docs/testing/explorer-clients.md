# Connect a client to ChemSpace Explorer

Codex, ChatGPT, Claude and MedChAImist act as clients. ChemSpace Copilot is the MCP server. It owns each dataset, map, saved selection and export. A client attached to the source run can reopen a selection by its artifact reference. Local clients under the same OS account can also read an explicitly shared selection across separate runs using a handoff link and the same workspace.

| Client | How it calls ChemSpace | Verification |
| --- | --- | --- |
| Codex | Install the ChemSpace plugin and connect over local stdio. | Codex reopened the selection saved by Claude Code. With the source session and run explicitly configured, it compared that selection with the whole map and exported the CSV and SDF from a different working directory. |
| Claude Code | Install the ChemSpace plugin and connect over local stdio. | Claude Code 2.1.337 imported the bundled dataset, opened its map and saved N7 using its installed plugin. A scripted loopback model supplied the tool choices. |
| MedChAImist | Add ChemSpace in **Settings → MCP servers**. Select `explorer-readonly` for reading, or `explorer` to save and export. | Its native MCP client retrieved the same N7 saved in Claude Code and read by Codex. Its workbench displayed a map, two original stereoisomers and three assays across a restart. The cloud check covers the 0.5.3 release and upstream main. |
| ChatGPT web and Claude web | Register a reachable HTTPS MCP endpoint as an app or custom connector, with access enabled for the user’s account/workspace. | Local Streamable HTTP and authorization checks passed. Actual signed-in web connections and the institution’s identity provider remain deployment checks. |
| Claude Desktop | Configure local stdio or use the unsigned development bundle. | The bundle validator and fresh stdio sessions passed. Native macOS Desktop installation and signing remain release checks. |
| Agno and LangGraph | Connect their MCP clients to the same Explorer server. | Agno reopened the saved run. The LangGraph recipe restored the run and selection references from a SQLite checkpoint. |

Both native plugins were tested on Linux from full and CPU wheels installed outside the checkout. The tests ran setup twice, started both clients in a fresh project without the server on PATH or a workspace environment variable, and compared the selection checksum and original assay rows. A pre-existing unrelated plugin and its settings survived. Claude Code used scripted local model responses. Signed-in subscription entitlement and usage limits are managed by the host. The CPU server also passed the stock MedChAImist client tests against released 0.5.3 and the current main checkout. Its read-only HTTP endpoint returned 401 without a valid credential and returned the saved N7 records to an authorized MCP client.

For the N7 example, verify two original stereoisomers A/A1 and B/B1, and three observations r01 (= 10 nM), r02 (< 10 nM) and r03 (= 20 nM). The selection reference and membership checksum identify the result across clients. The source checkout includes local setup in `plugins/chemspace-copilot/README.md` and `examples/medchaimist/README.md`. The remote setup is in `examples/mcp/chatgpt_remote.md`. [MedChAImist source](https://github.com/AxelRolov/MedChAImist/tree/main) · [ChatGPT developer mode](https://platform.openai.com/docs/guides/developer-mode) · [Claude custom connectors](https://support.claude.com/en/articles/11175166-getting-started-with-custom-connectors-using-remote-mcp)

## Local selection handoffs

The installed plugins enable local handoffs. For a manually configured local stdio server, add `--local-handoffs`. Both clients use the same OS account and private user-controlled workspace.

| User request | Source client, writable Explorer | Receiving client |
| --- | --- | --- |
| Inspect one saved selection | Call `explorer_share_selection(selection_ref)` and give the user its `handoff_ref`. | Call `explorer_open_handoff(handoff_ref)` on either Explorer profile to read the selected rows, counts and checksums. Paging verifies the source again. |
| Export files for that selection | When explicitly requested, call `explorer_share_selection(selection_ref, include_exports=True)` and give the user the new link. Earlier links keep their inspection-only permission. | Call `explorer_export_handoff(handoff_ref)` on writable `explorer`. Read the returned `csv_ref`, `sdf_ref` and `manifest_ref` as artifacts of this receiving run. |

The export reports the receiving `run_id` and `session_id`, file digests in `output_sha256`, and the original selection and membership checksums under `source`. The `provenance_ref` records the connection to the source. For N7, check the exported SDF for A/A1 and B/B1 and the assay CSV for r01, r02 and r03 with their original relations and units. To compare with other regions of the map, connect to the source run using its session and run IDs.

The link is local to the account and workspace path where it was created. A group-writable lab directory requires a separate access model. Linux tests cover separate chats, client restarts and working directories. The host filesystem must support opening local files relative to a directory descriptor without following symbolic links. Native Windows Python lacks that capability. Remote HTTP clients use their configured access to the source run.

## Local restore drill

Stop writers to the local Explorer workspace before making a filesystem backup. Restore a complete copy to a new directory. Set `CHEMSPACE_WORKSPACE` to that directory and keep the original session ID. Reopen the saved selection, compare its membership checksum and export the structures and observations. This tests a cold, single-workspace restore. Database, live multi-writer and object-store backups require their own restore checks.

The installed-package smoke test runs the drill using a disposable example. It makes the original storage path unavailable before trying the restored copy. Run it with the Python environment that contains the standalone wheel and RDKit.

```sh
python packaging/explorer/smoke_install.py --command chemspace-explorer
```

## HTTP access for incoming clients

For a private Streamable HTTP server, set `CS_COPILOT_MCP_AUTH_TOKEN` in the server environment. Configure the connecting client or trusted gateway to send `Authorization: Bearer <token>`. The server grants holders of this shared credential access to the tools and run selected at startup. Use `explorer-readonly` with an explicit session and run for read-only access.

A local HTTP test started the server with model execution disabled. Missing and incorrect credentials returned HTTP 401. With the configured token, an MCP client reopened N7 and verified its membership checksum, two compound/batch identities, and all three original assay observations. The server denied a read from a different run and an attempt to import a dataset.

A hosted client that requires OAuth needs a reachable HTTPS gateway and an identity provider. The gateway handles user sign-in and authorization, then authenticates to the private ChemSpace upstream. A ChatGPT or Claude subscription governs features available in that host. Access to a ChemSpace run comes from the server or gateway credential. The local test exercises the private upstream. Hosted sign-in and account entitlements require a check in the target deployment.
