# Agno sessions and Explorer runs

For a local lab agent, install ChemSpace Copilot with its MCP dependencies and run
the example from the repository root. It uses Agno's actual MCP tool entrypoints
to import the bundled registry, open a map, and save node N7. The result includes
`run_id`, `selection_ref`, original structures, and source-qualified measurements.

```sh
python examples/agno/explorer.py --workspace ./lab --session-id study
python examples/agno/explorer.py --workspace ./lab --session-id study \
  --run-id RUN_ID --selection-ref SELECTION_REF
```

Use the IDs returned by the first command in the second. The second connection
opens the same run using the read-only Explorer profile. A lab that already
operates an Agno model can pass the connected `MCPTools` to its own agent. The
example drives those calls deterministically and requires no model key.

To calculate molecular properties on the saved original structures, configure
the executable in the environment that launches Agno. The Agno client calls
`explorer_analyze_properties` on the write profile. Copy the returned analysis
reference into the read command to pin the same calculation after a restart.

```sh
CHEMSPACE_MEDCHAIMIST=/absolute/path/to/medchaimist \
  python examples/agno/explorer.py --workspace ./lab --session-id study \
  --run-id RUN_ID --selection-ref SELECTION_REF --analyze
python examples/agno/explorer.py --workspace ./lab --session-id study \
  --run-id RUN_ID --selection-ref SELECTION_REF --analysis-ref ANALYSIS_REF
```

For a native conversation, build a specialist or coordinated team with your
configured Agno model. The team builder accepts `chembl_downloader`, `gtm_agent`,
`chemoinformatician` and `report_generator` through `specialists` for data
analysis. Omitting that argument builds the full production team.

```python
from cs_copilot.agents import AgnoSession, get_cs_copilot_agent_team

team = get_cs_copilot_agent_team(model, specialists=["gtm_agent", "report_generator"])
with AgnoSession(team, session_id="registry-study") as chat:
    run_id = chat.run.layout.run_id
    with chat.turn() as agent:
        reply = agent.run(question)
```

Use the same storage workspace and session ID when reopening a native chat on
a fresh agent. Pass `run_id=run_id` for scientific run state, or pass
`saved_state=...` when restoring Agno session state. Configure Agno's database
to retain conversation history across processes. Each turn finalizes completed
or failed delegated tasks. Closing the handle leaves the chat resumable.
