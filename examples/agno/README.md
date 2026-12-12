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

To inspect the stereochemical drawings, add `--structures-dir ./drawings` to either command.
The example requests the original selection through Agno's `MCPTools`, checks its native PNG images
against the source records and saves an offline `index.html`, individual PNGs and `index.json`.
On the bundled N7 selection the two drawings show opposite stereochemistry. The original assay
table distinguishes the exact 10 nM measurement from the observation below 10 nM.

To save a rectangular area through Agno, supply two opposite corners from the map.
On the bundled grid, the rectangle from N3 to N7 covers N3, N4, N6 and N7.
It returns compounds A, B and C, including the original observation `r02 < 10 nM`.
Pass the returned run and selection references to the same read-only command above to reopen it.

```sh
python examples/agno/explorer.py --workspace ./lab --session-id region-study --region N3 N7
```

To compare two saved selections on the same map, give Agno both references and their original run. The result includes the shared and exclusive compound, structure and observation IDs. The per-node counts place both selections on one scale.

```sh
python examples/agno/explorer.py --workspace ./lab --session-id study \
  --run-id RUN_ID --selection-ref LEFT_SELECTION_REF --compare-with RIGHT_SELECTION_REF
```

To compare two selections shared by another local client, ask that client for a handoff link
for each selection on the same map. Start a fresh Agno session in the same local workspace:

```sh
python examples/agno/explorer.py --workspace ./lab --session-id review --compare-handoffs
```

Paste each link at its hidden prompt. A script can supply the two links on standard input,
one per line. Agno returns the compound, batch and observation IDs shared by the selections,
the IDs unique to each side, and counts for the map nodes occupied by those selections.
For N7 (A and B) compared with B and C, the shared evidence is compound B, batch B1 and observation r03.

To continue an analysis after the original run closes, ask the originating client
to share the selection with exports enabled. Run Agno in the same local workspace
and paste the link at the hidden prompt (or pass it on standard input).

```sh
python examples/agno/explorer.py --workspace ./lab --session-id follow-up --continue-handoff --compound A
```

Agno opens a child dataset containing the shared records, computes its own map,
saves compound A, and exports its SDF and assay CSV. The response includes the
child selection and export references, a reference to its source evidence and
the snapshot checksum. For the example N7 selection, A is batch A1 with two
observations, `r01 = 10 nM` and `r02 < 10 nM`. Use compound IDs when following a
structure onto a new map. Node IDs describe positions on one specific map.

To try lab-specific CSV headers through Agno, run the synthetic example below. It calls `explorer_preview_import` with the [explicit column mapping](../lab-import/columns.json), passes the returned checksum to `explorer_import_dataset`, and saves both original sample IDs. This automated example uses a known mapping. In a live agent, present the field assignments, measurement samples and exclusions to the chemist before using the preview checksum to import.

```sh
python examples/agno/explorer.py --workspace ./lab --lab-example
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
