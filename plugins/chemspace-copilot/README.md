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

Both plugins open the standard workflow catalog by default. To show just the
Explorer operations plus the read-only `search` and `fetch` tools, run
the following before starting either client. Use `explorer-readonly` to expose
only inspection, selection lookup, comparison, search and fetch.

```sh
export CS_COPILOT_MCP_PROFILE=explorer
```

To calculate properties on an existing selection, make the installed
`medchaimist` executable available on the server’s PATH or set
`CHEMSPACE_MEDCHAIMIST` to its absolute path before launching the client.
Ask it to run `explorer_analyze_properties` on the saved selection and keep
the returned analysis reference. An `explorer-readonly` connection can
subsequently read that revision through `explorer_get_selection`.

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
