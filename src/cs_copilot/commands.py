"""Console entry point for the interactive agent and the offline Explorer demo."""

import argparse
import json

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
    demo = commands.add_parser("demo", help="Explore the offline reference map.")
    demo.add_argument("--node", help="Inspect a grid node such as N7.")
    demo.add_argument(
        "--json", action="store_true", help="Print the map and selected rows as JSON."
    )
    args = parser.parse_args(argv)
    if args.command is None:
        from cs_copilot.cli import main as run_interactive

        run_interactive()
        return
    if args.command in {"explorer", "doctor"}:
        try:
            result = execute(args, distribution=distribution)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.exit(1, f"{program}: {error}\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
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
