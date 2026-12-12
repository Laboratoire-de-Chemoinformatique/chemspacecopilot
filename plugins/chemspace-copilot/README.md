# ChemSpace Copilot for Claude Code and Codex

## Set up the clients you use

Install Codex CLI, Claude Code, or both, and sign in to the client with your usual account. For maps, selections and exports, install the CPU Explorer wheel with its MCP extra in a Python 3.12 environment. The example uses the local release candidate:

```sh
python3.12 -m venv ~/.venvs/chemspace-explorer
~/.venvs/chemspace-explorer/bin/python -m pip install './cs_copilot_explorer-0.4.1rc10-py3-none-any.whl[mcp]'
~/.venvs/chemspace-explorer/bin/chemspace-explorer setup codex claude
```

Ask your client to “Import gtm-v1, open the NCI reference GTM and inspect the ChEMBL and NCI compounds at N6.” Use `chemspace-explorer demo --html gtm.html` to browse the full interactive overlay locally.

For one client, give only its name. If working from a checkout, use `'./packaging/explorer[mcp]'` in the install command. If you also use the full Agno team or other scientific workflow profiles, keep your full installation and run `cscopilot setup codex claude` there. From a full source checkout, its one-command equivalent is `uv run --frozen --extra mcp cscopilot setup codex claude`.

Setup registers the native plugin `chemspace-copilot@chemspace-local` with the selected clients. It records the absolute server executable and a default local workspace, normally `~/.local/share/chemspace-copilot`. To pick another directory, add `--workspace "/path/to/lab data"`. Keep the Python installation containing that server at its recorded path.

Restart each selected client. In a new terminal or project, launch `codex` or `claude` normally and ask “Use ChemSpace to show the two original structures and the three observations in N7 of the bundled example.” The same native plugin is available when you work on your own datasets.

Both plugins start in the `explorer` profile. You can open maps, inspect assay
rows, save or compare selections, and export original records. For an
inspection-only session, start your client with
`CS_COPILOT_MCP_PROFILE=explorer-readonly`. To use the broader workflow catalog or the `chemspace-orchestrate` skill, register the full package with `cscopilot setup` and set the following before starting the client. Direct `cscopilot-mcp` invocations default to `standard`.

```sh
export CS_COPILOT_MCP_PROFILE=standard
```

## Use your existing subscription

Sign in to Codex CLI with a ChatGPT account that includes Codex, or sign in to Claude Code with a Claude plan that includes Claude Code. After installing the plugin, launch the client normally and ask it to use ChemSpace. The client starts the local ChemSpace MCP server. Your subscription supplies the assistant and its usage limits. The Explorer tools run locally without a ChemSpace, OpenAI or Anthropic API key. The standalone Agno chat is a separate entry point with its own model configuration. [Codex sign-in](https://developers.openai.com/codex/auth/) · [Claude Code authentication](https://code.claude.com/docs/en/authentication)

## Preview your own CSV files

Give a writable Explorer chat access to your registry and assay CSVs. For example, ask **“Preview these two files. Both use ‘Vendor ID’ for compound_id, and the assay file uses ‘Reported value’ for value. Show me the mapping, example IDs, assay qualifiers and units, and any exclusions. Wait for my confirmation before importing.”**

Review the sample and any issues. Then ask **“Import the files with that mapping and the checksum from the preview, and open the map.”** If either file or the mapping changes, preview it again. ChemSpace reads the units and relations recorded in the source. [Full CLI example and required fields](../../docs/getting-started/explorer.md#import-your-records)

## Manage the installation

Run `codex plugin list` or `claude plugin list` to see the registered ChemSpace plugin. If the client reports a missing server after a Python environment move, run setup from the replacement environment and restart the client. If the client asks for project or tool approval, review the ChemSpace server and workspace before enabling the connection.

Use `codex plugin remove chemspace-copilot@chemspace-local` or `claude plugin uninstall chemspace-copilot@chemspace-local` to remove that client's plugin. The maps, selections and exports live in the ChemSpace workspace.

For a manually managed MCP installation, sample client configurations are in `examples/mcp/claude_code.json` and `examples/mcp/codex.toml`. A developer who already registered the source checkout directly can continue using `chemspace-copilot@personal` in Codex or `chemspace-copilot@chemspace` in Claude Code. Choose one installation method per client to keep the tool list clear.

## See a selection’s structures

In the source chat, ask **“Open my saved N7 selection and show its two stereoisomers with their compound and batch IDs. Save an offline contact sheet and individual structure PNGs in a new folder called n7-drawings.”** The sheet includes A/A1, B/B1 and their original assay observations. From the CLI, use `chemspace-explorer get --selection "$selection_ref" --structures-dir ./n7-drawings` and open `n7-drawings/index.html`. [Structure drawing and paging options](../../docs/getting-started/explorer.md#download-2-d-structure-drawings)

## Select a rectangular region

In a fresh Codex or Claude Code chat, ask **“Import the bundled explorer-v1 example, open its map, then inspect the rectangle from N3 to N7. Show the original assay values with their units and qualifiers, and save that rectangle as Upper left.”** These opposite corners include N3, N4, N6 and N7. Expect three compound/batch records and four observations, including `r02 < 10 nM`. You can also use `chemspace-explorer inspect --map "$map_ref" --region N3 N7` in the source session. [Save and verify the same region from the CLI](../../docs/getting-started/explorer.md#inspect-and-save-a-rectangle)

## Compare selections in a CLI chat

In the source chat, ask **“Import the bundled explorer-v1 example and open its map. Save node N7 as Stereo pair and save compounds B and C together as a second selection. Compare Stereo pair on the left with B and C on the right, and save the figure as comparison.png in this folder.”** The PNG shows both selections on the same grid and count scale. The shared compound is B, with assay observation r03. A appears only on the left and C only on the right. For an existing pair, give the client both selection references, the source session, and the desired filename. [Comparison command and output](../../docs/getting-started/explorer.md#compare-two-saved-selections)

## Open a saved selection in another client

Set up both clients under the same operating-system account with the same private local Explorer workspace. Use a directory the account controls, such as the default installed by setup. If you previously set `CS_COPILOT_RUN_ID` to the source run, unset it before starting the receiving client so it can create its own run.

1. In a fresh Claude Code chat, ask **“Use ChemSpace to import the bundled explorer-v1 example, open its map, save node N7 as Stereo pair, and give me a local handoff link for Codex. Include exports of the selected structures and original assay rows.”**
2. In a fresh Codex chat using the default writable Explorer profile, paste the `cscopilot://handoffs/…` link and ask **“Open this selection, show the three assay measurements with their qualifiers, and export its structure SDF and assay CSV into this run. Give me the file and manifest references.”**

The example works in either direction. The files belong to the receiving run and retain the original compound, batch and observation IDs. The manifest and provenance references connect that export to the saved source selection. To download the files after closing the chat, use the receiving session ID and manifest reference. [Download the exported records](../../docs/getting-started/explorer.md#use-explorer-from-codex-or-claude-code)

For inspection only, simply ask for a handoff link and ask the recipient to show the selected records. These links also work with `explorer-readonly`. Existing inspection links keep that permission. If you later need the files, ask the source chat to share the same selection again with exports included and paste the new link into a writable chat.

To keep analyzing the shared stereo pair, paste the export-enabled link into a fresh writable chat and ask **“Continue analysis in this run. Open the new map, save compound A alone and export its original assays and structure.”** The receiving run gets its own dataset containing just A and B. The export for A contains observations r01 and r02, including the original `<10 nM` measurement. The returned `continuation_ref` identifies the saved source selection, including when its run is already complete.

To compare two saved selections in a fresh chat, ask the source client to share both from the same run and map. Paste the two links into the recipient and say **“Compare the first handoff on the left with the second on the right. Which original compounds and assay observations do they share?”** The receiving plugin calls `explorer_compare_handoffs` using its own run. Read-only links give it the membership differences and counts for nodes occupied by either selection. On the bundled example, N7 compared with compounds B and C shares compound B, batch B1 and observation r03.

Local handoffs were verified on Linux. They require directory-relative file access with symlink protection, which native Windows Python does not provide.

If you installed a previous candidate, update the wheel, rerun setup and restart the clients to load the new tools.

To **compare with other regions of the original map**, connect to the source run explicitly. Use the same workspace, set `SESSION_ID` and `CS_COPILOT_RUN_ID` to the values returned on save, restart the client and supply the original `selection_ref`. Stock MedChAImist can inspect a local handoff through its existing MCP settings. [MedChAImist setup](../../examples/medchaimist/README.md)
