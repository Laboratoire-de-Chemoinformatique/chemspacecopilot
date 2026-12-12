"""Console entry point for the interactive agent and the offline Explorer demo."""

import argparse
import json
from pathlib import Path

from cs_copilot.client_setup import add_command, setup_clients
from cs_copilot.examples.explorer import inspect_reference
from cs_copilot.explorer.cli import add_commands, execute


def _print_map(view: dict, program: str) -> None:
    print(f"ChemSpace Explorer · {view['source']}")
    print(view["description"])
    print("\nMap · each cell shows node:compound count")
    counts = view["node_compound_counts"]
    for row in reversed(view["grid"]):
        labels = []
        for node in row:
            label = f"{node}:{counts[node]}"
            labels.append(f"[{label}]" if node == view["node"] else f" {label} ")
        print("  ".join(labels))

    counts = view["selection_counts"]
    region = view["node"] or "All mapped nodes"
    compounds = counts["compounds"]
    observations = counts["observations"]
    print(
        f"\n{region} · {compounds} compound{'s' if compounds != 1 else ''} · "
        f"{observations} observation{'s' if observations != 1 else ''}"
    )
    for compound in view["compounds"]:
        print(f"  {compound['compound_id']}  {compound['batch_id']}  {compound['smiles']}")
    if view["observations"]:
        print("\nObservation  Compound  Batch  Assay    Endpoint  Measurement")
        for row in view["observations"]:
            print(
                f"{row['observation_id']:<11}  {row['compound_id']:<8}  "
                f"{row['batch_id']:<5}  {row['assay_id']:<7}  {row['endpoint']:<8}  "
                f"{row['relation']} {row['value']} {row['unit']}"
            )
    for compound_id, reason in view["exclusions"].items():
        print(f"\nExcluded from map: {compound_id} ({reason})")
    if view["node"] is None:
        print(f"\nInspect a region with: {program} demo --node N7")


def main(
    argv: list[str] | None = None, *, program: str = "cscopilot", distribution: str = "cs-copilot"
) -> None:
    """Run the original interactive agent by default, or inspect the demo."""
    parser = argparse.ArgumentParser(
        prog=program,
        description="Open the interactive Agno agent, or explore the bundled reference map.",
    )
    commands = parser.add_subparsers(dest="command")
    add_commands(commands)
    add_command(commands)
    demo = commands.add_parser(
        "demo", help="Open the fitted GTM with --html, or inspect assay records in the terminal."
    )
    demo.set_defaults(action="demo")
    examples = demo.add_mutually_exclusive_group()
    examples.add_argument(
        "--library",
        choices=["chembl", "nci", "both"],
        help="Show one library or both on the shared GTM with --html.",
    )
    examples.add_argument(
        "--node", help="Use the illustrative assay fixture and inspect a node such as N7."
    )
    demo.add_argument(
        "--html",
        type=Path,
        metavar="FILE",
        help="Write the offline ChEMBL and NCI GTM to a new file. With --node, save an assay fixture selection instead.",
    )
    demo.add_argument("--workspace", type=Path, help="Local workspace for the saved HTML demo.")
    demo.add_argument("--session-id", help="Owning session for the saved HTML demo.")
    demo.add_argument(
        "--json", action="store_true", help="Print the map and selected rows as JSON."
    )
    args = parser.parse_args(argv)
    if args.command == "demo" and args.library and args.html is None:
        demo.error("--library requires --html FILE")
    if args.command == "setup":
        try:
            setup_clients(args.clients, args.workspace, distribution=distribution)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"{program}: {error}\n")
        return
    if args.command is None:
        from cs_copilot.cli import main as run_interactive

        run_interactive()
        return
    if args.command in {"explorer", "doctor"} or args.html is not None:
        try:
            result = execute(args, distribution=distribution)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.exit(1, f"{program}: {error}\n")
        if args.command == "demo" and not args.json and args.node is None:
            print(f"Fitted GTM · {result['counts']['source_compounds']:,} compounds")
            print(f"HTML       {result['downloaded']['view_ref']}")
            print(f"Workspace  {result['workspace']}")
            print(f"Session    {result['session_id']}")
            print(f"Map        {result['map_ref']}")
        elif args.command == "demo" and not args.json:
            print(f"Saved illustrative reference selection {result['node']}")
            print(f"Compounds  {result['counts']['source_compounds']}")
            print(f"Assays     {result['counts']['assay_observations']} observations")
            for row in result["exclusions"]:
                print(f"Excluded   {row['compound_id']}/{row['batch_id']} ({row['reason']})")
            print(f"HTML       {result['downloaded']['view_ref']}")
            print(f"Workspace  {result['workspace']}")
            print(f"Session    {result['session_id']}")
            print(f"Run        {result['run_id']}")
            print(f"Selection  {result['selection_ref']}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.workspace is not None or args.session_id is not None:
        demo.error("Use --html FILE to save a demo in a workspace or session.")
    try:
        view = inspect_reference(args.node)
    except ValueError as error:
        demo.error(str(error))
    if args.json:
        print(json.dumps(view, ensure_ascii=False, indent=2))
    else:
        _print_map(view, program)


if __name__ == "__main__":
    main()
