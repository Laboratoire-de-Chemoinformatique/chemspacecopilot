"""Render the stable node counts as a portable, headless scientific figure."""

import io
import textwrap

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def map_png(grid, counts, method, *, region_bounds=None):
    figure = Figure(figsize=(6.4, 4.8), dpi=110, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    values = [[counts[node] for node in row] for row in grid]
    maximum = max(1, max(max(row) for row in values))
    image = axes.imshow(values, origin="lower", cmap="Blues", vmin=0, vmax=maximum)
    if region_bounds is not None:
        from matplotlib.patches import Rectangle
        from matplotlib.patheffects import withStroke

        left, bottom, right, top = region_bounds
        outline = Rectangle(
            (left - 0.5, bottom - 0.5),
            right - left + 1,
            top - bottom + 1,
            fill=False,
            edgecolor="#6137a0",
            linewidth=2,
            clip_on=False,
            zorder=4,
            path_effects=[withStroke(linewidth=4, foreground="white")],
        )
        axes.add_patch(outline)
    if len(grid) <= 8 and len(grid[0]) <= 8:
        for y, row in enumerate(grid):
            for x, node in enumerate(row):
                count = counts[node]
                axes.text(
                    x,
                    y,
                    f"{node}\n{count}",
                    ha="center",
                    va="center",
                    color="white" if count > maximum * 0.6 else "#122238",
                )
    if method["name"] == "illustrative-reference/v1":
        axes.set(title="Illustrative reference map", xlabel="Grid column", ylabel="Grid row")
        axes.set_xticks(range(3))
        axes.set_yticks(range(3))
    elif method["name"] == "fitted-gtm/v1":
        axes.set(title="Fitted GTM map", xlabel=method["x"], ylabel=method["y"])
        for size, set_ticks in ((len(grid[0]), axes.set_xticks), (len(grid), axes.set_yticks)):
            positions = np.linspace(0, size - 1, num=min(size, 7), dtype=int)
            set_ticks(positions, labels=[str(i + 1) for i in positions])
    else:
        axes.set(title="Chemical-space descriptor map", xlabel=method["x"], ylabel=method["y"])

        def intervals(edges):
            low, high = edges
            return [f"< {low}", f"[{low}, {high})", f"≥ {high}"]

        axes.set_xticks(range(3), labels=intervals(method["x_edges"]))
        axes.set_yticks(range(3), labels=intervals(method["y_edges"]))
    colorbar = figure.colorbar(image, ax=axes, label="Distinct source compounds in node")
    colorbar.locator.set_params(integer=True)
    buffer = io.BytesIO()
    canvas.print_png(buffer, metadata={"Software": "ChemSpace Copilot Explorer"})
    return buffer.getvalue()


def comparison_figure(result):
    """Draw both verified selections on the source grid using one global count scale."""
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    comparison = result["comparison_map"]
    if comparison["origin"] != "lower-left":
        raise ValueError("Unsupported comparison map origin")
    rows, columns = comparison["grid_shape"]
    maximum = comparison["scale_max"]
    preview = comparison["cell_preview"]
    figure = Figure(figsize=(10.5, 7), dpi=150, layout="constrained")
    layout = figure.add_gridspec(3, 3, height_ratios=[0.50, 3, 1.3], width_ratios=[1, 1, 0.05])
    header = figure.add_subplot(layout[0, :])
    header.set_axis_off()
    header.text(0, 0.74, "Saved selection comparison", fontsize=19, weight="bold")
    header.text(0, 0.14, f"Map method   {comparison['method']}", fontsize=11)
    header.text(
        1,
        0.14,
        "Membership SHA-256   "
        f"Left {result['left_membership_sha256'][:12]}   ·   Right {result['right_membership_sha256'][:12]}",
        ha="right",
        fontsize=9,
        color="#465664",
    )
    colors = colormaps["Blues"].with_extremes(bad="#adb5bd")
    scale = Normalize(vmin=0, vmax=max(1, maximum))
    totals = result["source_compounds"]
    for index, side in enumerate(("left", "right")):
        axis = figure.add_subplot(layout[1, index])
        values = np.full((rows, columns), np.nan)
        for cell in comparison["cells"]:
            x, y = cell["x"], cell["y"]
            count = cell[f"{side}_compounds"]
            values[y, x] = count
            if max(rows, columns) <= 6:
                axis.text(
                    x,
                    y,
                    f"{cell['node']}\n{count}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if count > maximum * 0.6 else "#172738",
                )
        image = axis.imshow(
            values, origin="lower", interpolation="nearest", cmap=colors, norm=scale
        )
        for axis_key, set_ticks in (("x", axis.set_xticks), ("y", axis.set_yticks)):
            ticks = comparison[axis_key]["ticks"]
            positions = np.linspace(0, len(ticks) - 1, min(len(ticks), 6), dtype=int)
            set_ticks(positions, labels=[ticks[p] for p in positions], fontsize=9)
        count = totals["both"]["count"] + totals[f"{side}_only"]["count"]
        population = f"{count:,} compound" + ("" if count == 1 else "s")
        title = f"{side.title()}   ·   {population}" + (" (empty)" if count == 0 else "")
        label = " ".join(result[f"{side}_label"].split())
        label = textwrap.fill(label, width=32, max_lines=2, placeholder="…")
        axis.set_title(f"{title}\n{label}", fontsize=11, parse_math=False)
        axis.set(xlabel=comparison["x"]["label"], ylabel=comparison["y"]["label"])
    color_axis = figure.add_subplot(layout[1, 2])
    ticks = np.linspace(0, maximum, min(maximum + 1, 6), dtype=int)
    figure.colorbar(
        image,
        cax=color_axis,
        ticks=ticks,
        label="Distinct compounds per node",
        **({} if maximum else {"boundaries": [-0.5, 0.5], "values": [0]}),
    )
    footer = figure.add_subplot(layout[2, :])
    footer.set_axis_off()
    footer.text(
        0,
        0.90,
        f"Map cells shown   {preview['returned_cells']:,} of {preview['total_cells']:,}"
        + ("" if preview["complete"] else "   ·   Gray cells are outside this preview."),
        fontsize=10,
    )
    labels = ["Membership across the full selections", "Left only", "Both", "Right only"]
    lines = [
        [
            label,
            *[f"{result[key][part]['count']:,}" for part in ("left_only", "both", "right_only")],
        ]
        for key, label in (
            ("source_compounds", "Source compounds"),
            ("structure_records", "Compound / batch records"),
            ("observations", "Assay observations"),
        )
    ]
    table = footer.table(
        cellText=lines,
        colLabels=labels,
        cellLoc="left",
        colLoc="left",
        colWidths=[0.52, 0.16, 0.16, 0.16],
        bbox=[0, 0, 1, 0.76],
        edges="horizontal",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, _), cell in table.get_celld().items():
        cell.PAD = 0.03
        cell.set_edgecolor("#cdd4da")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_text_props(weight="bold")
    return figure


def comparison_png(result):
    """Encode the figure and its exact selection and map references without publishing it."""
    import json

    provenance = {
        key: result[key]
        for key in (
            "map_ref",
            "left_ref",
            "right_ref",
            "left_membership_sha256",
            "right_membership_sha256",
        )
    }
    buffer = io.BytesIO()
    FigureCanvasAgg(comparison_figure(result)).print_png(
        buffer,
        metadata={
            "Software": "ChemSpace Copilot Explorer",
            "Description": json.dumps(provenance, sort_keys=True),
        },
    )
    return buffer.getvalue()
