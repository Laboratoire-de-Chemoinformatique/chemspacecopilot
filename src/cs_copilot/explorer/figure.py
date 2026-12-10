"""Render the stable node counts as a portable, headless scientific figure."""

import io

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def map_png(grid, counts, method):
    figure = Figure(figsize=(6.4, 4.8), dpi=110, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    values = [[counts[node] for node in row] for row in grid]
    maximum = max(1, max(max(row) for row in values))
    image = axes.imshow(values, origin="lower", cmap="Blues", vmin=0, vmax=maximum)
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
