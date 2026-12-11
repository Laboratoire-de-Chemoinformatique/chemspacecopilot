# ChemSpace Copilot for Claude Code and Codex

Both clients use the same stdio MCP server and Explorer skill. Install the
ChemSpace Copilot checkout with its MCP extra first. From the checkout on a
POSIX system, run the commands below and start the client from that shell.
Set a private directory for the shared local data. The server executable must
remain on the client's PATH when the plugin is used.

```sh
uv sync --frozen --extra mcp
export PATH="$PWD/.venv/bin:$PATH"
export CHEMSPACE_WORKSPACE="$HOME/.local/share/chemspace-copilot"
```

Both plugins start in the `explorer` profile. You can open maps, inspect assay
rows, save or compare selections, and export original records. For an
inspection-only session, start your client with
`CS_COPILOT_MCP_PROFILE=explorer-readonly`. To use the full workflow catalog
or the `chemspace-orchestrate` skill, set the following before starting the
client. Direct `cscopilot-mcp` invocations default to `standard`.

```sh
export CS_COPILOT_MCP_PROFILE=standard
```

## Use your existing subscription

Sign in to Codex CLI with a ChatGPT account that includes Codex, or sign in to Claude Code with a Claude plan that includes Claude Code. After installing the plugin, launch the client normally and ask it to use ChemSpace. The client starts the local ChemSpace MCP server. Your subscription supplies the assistant and its usage limits. The Explorer tools run locally without a ChemSpace, OpenAI or Anthropic API key. The standalone Agno chat is a separate entry point with its own model configuration. [Codex sign-in](https://developers.openai.com/codex/auth/) · [Claude Code authentication](https://code.claude.com/docs/en/authentication)

## Claude Code

```sh
claude plugin marketplace add "$PWD"
claude plugin install chemspace-copilot@chemspace
```

Start Claude Code and invoke `/chemspace-copilot:chemspace-explorer`.
Ask it to show the original observations in N7 of the bundled example.

## Codex

```sh
codex plugin marketplace add "$PWD"
codex plugin add chemspace-copilot@personal
```

The existing Codex marketplace is named `personal`. Start Codex and ask it to
use the ChemSpace Explorer skill to inspect N7. Expect two compounds and three
observations, including one bounded value. The bundled grid is illustrative.

## Continue a saved selection in another client

Use the same data directory for both clients. Start the second client with the
session and run IDs that created the selection set in `SESSION_ID` and
`CS_COPILOT_RUN_ID` respectively. Supply the saved selection URI to the skill.
A run on a different machine requires shared authorized storage. Keep the run
variable unset to start a fresh run. Codex forwards these optional IDs and
`CHEMSPACE_WORKSPACE` from its environment when it starts the MCP server.
Restart the client after changing the variables.

For example, in Claude Code ask “Use ChemSpace Explorer to import these registry and assay files, open the map and save N7 as Stereo pair.” In a fresh Codex session connected to the same ChemSpace run, ask “Open SELECTION_REF, compare it with the whole map, then export the original structures and assay rows.” Stock MedChAImist can reopen that selection through its native MCP settings. All three clients call the same ChemSpace service. [MedChAImist setup](../../examples/medchaimist/README.md)
