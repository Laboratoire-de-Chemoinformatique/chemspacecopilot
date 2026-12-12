"""Unit tests for GTM plotting helpers and landscape dispatch."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import altair as alt
import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.chemography import gtm_operations
from cs_copilot.tools.chemography.gtm import GTMToolkit


def _local_s3_open_factory(tmp_path: Path):
    """Return an S3.open replacement that writes into the pytest temp dir."""

    def _open(path: str, mode: str = "rb"):
        target = Path(path)
        if not target.is_absolute():
            target = tmp_path / target.name
        target.parent.mkdir(parents=True, exist_ok=True)
        return open(target, mode)

    return _open


def _tool_names(toolkit: GTMToolkit) -> list[str]:
    """Extract registered tool names across agno toolkit implementations."""

    if isinstance(toolkit.functions, dict):
        return list(toolkit.functions.keys())

    names = []
    for function in toolkit.functions:
        names.append(getattr(function, "name", getattr(function, "__name__", None)))
    return [name for name in names if name]


def test_plan_analysis_records_preflight():
    toolkit = GTMToolkit()
    state = {}

    decision = toolkit.plan_analysis(
        analysis_intents=["density_landscape", "activity_landscape"],
        dataset_source="session_clean_dataset",
        session_state=state,
    )

    assert decision["can_proceed"] is True
    assert "gtm_save_density_plot" in decision["recommended_next_tools"]
    assert state["chemical_space_preflight"] == decision


def test_save_gtm_plot_supports_large_point_datasets(monkeypatch, tmp_path):
    """Large GTM point layers should export without Altair's default 5k row failure."""

    n_rows = 5001
    smiles_col = gtm_operations.SMILES_COLUMN
    df = pd.DataFrame({smiles_col: [f"C{i}" for i in range(n_rows)]})
    coords = pd.DataFrame(
        {
            "x": np.tile([1.2, 1.8, 2.2, 2.8], n_rows // 4 + 1)[:n_rows],
            "y": np.tile([1.2, 1.8, 2.2, 2.8], n_rows // 4 + 1)[:n_rows],
            "node_index": np.arange(n_rows) % 4,
        }
    )
    vis_info = pd.DataFrame(
        {
            smiles_col: df[smiles_col],
            "source": ["dataset"] * n_rows,
            "image": ["img"] * n_rows,
        }
    )
    responsibilities = np.full((n_rows, 4), 0.25)

    monkeypatch.setattr(
        gtm_operations,
        "data_load_and_prep",
        lambda *_args, **_kwargs: (
            SimpleNamespace(num_nodes=4),
            df.copy(),
            responsibilities,
            responsibilities,
        ),
    )
    monkeypatch.setattr(gtm_operations, "calculate_latent_coords", lambda *_args, **_kwargs: coords)
    monkeypatch.setattr(
        gtm_operations,
        "encode_molecules",
        lambda *_args, **_kwargs: vis_info.copy(),
    )
    monkeypatch.setattr(gtm_operations.S3, "open", _local_s3_open_factory(tmp_path))

    def _fake_save(self, fp, format=None, **kwargs):
        fp.write(b"png-bytes")

    monkeypatch.setattr(gtm_operations.alt.TopLevelMixin, "save", _fake_save)

    monkeypatch.setattr(
        gtm_operations, "calculate_nn_preservation_per_sample", lambda *_: np.full(n_rows, np.nan)
    )
    with alt.data_transformers.enable("default", max_rows=5000):
        result = gtm_operations.save_gtm_plot("large_projection.csv", "model.pkl.gz")

    html_path = tmp_path / "model_gtm_plot.html"
    png_path = tmp_path / "model_gtm_plot.png"

    assert "GTM plot saved to S3" in result
    assert html_path.exists()
    assert png_path.exists()
    assert "vegaEmbed" in html_path.read_text()
    assert alt.data_transformers.active == "default"


def test_save_gtm_plot_styles_projected_compounds_as_red_larger_points(monkeypatch, tmp_path):
    """Projected compound points on density GTM plots should use the analog overlay style."""

    smiles_col = gtm_operations.SMILES_COLUMN
    df = pd.DataFrame({smiles_col: ["CCO", "CCN"]})
    coords = pd.DataFrame({"x": [1.2, 1.8], "y": [1.2, 1.8], "node_index": [0, 3]})
    vis_info = pd.DataFrame(
        {smiles_col: ["CCO", "CCN"], "source": ["analogs", "analogs"], "image": ["a", "b"]}
    )
    responsibilities = np.full((2, 4), 0.25)
    calls = {}
    monkeypatch.setattr(gtm_operations.S3, "open", _local_s3_open_factory(tmp_path))

    monkeypatch.setattr(
        gtm_operations,
        "data_load_and_prep",
        lambda *_args, **_kwargs: (
            SimpleNamespace(num_nodes=4),
            df.copy(),
            responsibilities,
            responsibilities,
        ),
    )
    monkeypatch.setattr(gtm_operations, "calculate_latent_coords", lambda *_args, **_kwargs: coords)
    monkeypatch.setattr(gtm_operations, "encode_molecules", lambda *_args, **_kwargs: vis_info)

    def _fake_points_chart(**kwargs):
        calls.update(kwargs)
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1]})).mark_circle()

    monkeypatch.setattr(gtm_operations, "altair_points_chart", _fake_points_chart)
    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", lambda *_args, **_kwargs: None)

    agent = SimpleNamespace(session_state={})
    result = gtm_operations.save_gtm_plot("analogs.csv", "model.pkl.gz", agent=agent)

    assert "GTM plot saved to S3" in result
    assert calls["points_color"] == gtm_operations.PROJECTED_POINTS_COLOR
    assert calls["points_size"] == gtm_operations.PROJECTED_POINTS_SIZE
    assert calls["points_size"] > gtm_operations.DEFAULT_POINTS_SIZE
    assert calls["points_opacity"] == gtm_operations.PROJECTED_POINTS_OPACITY
    figures = agent.session_state["session_objects"]["figures"]
    assert list(figures) == ["fig_001"]
    figure = figures["fig_001"]
    assert figure["figure_kind"] == "gtm_density"
    assert figure["renderer"] == "altair"
    assert figure["report_role"] == "inline_static"
    assert figure["paths"]["png_path"].endswith("model_gtm_plot.png")
    assert figure["color_encoding"]["encoded_variable"] == "compound density per GTM node"
    assert figure["overlays"][0]["color"] == gtm_operations.PROJECTED_POINTS_COLOR


@pytest.mark.parametrize(
    ("landscape_type", "renderer_name", "table", "expected_suffix"),
    [
        (
            "density",
            "altair_discrete_density_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_density": [1.0, 2.0, 3.0, 4.0],
                }
            ),
            "_altair_density_landscape",
        ),
        (
            "classification",
            "altair_discrete_class_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "first_class_prob": [0.1, 0.2, 0.3, 0.4],
                    "second_class_prob": [0.9, 0.8, 0.7, 0.6],
                    "first_class_density": [1.0, 1.0, 1.0, 1.0],
                    "second_class_density": [2.0, 2.0, 2.0, 2.0],
                }
            ),
            "_altair_classification_landscape",
        ),
        (
            "regression",
            "altair_discrete_regression_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_reg_density": [5.0, 6.0, 7.0, 8.0],
                }
            ),
            "_altair_regression_landscape",
        ),
        (
            "query",
            "altair_discrete_query_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "criteria_satisfied": ["yes", "no", "yes", "no"],
                }
            ),
            "_altair_query_landscape",
        ),
    ],
)
def test_save_gtm_landscape_plot_dispatches_to_matching_renderer(
    monkeypatch, tmp_path, landscape_type, renderer_name, table, expected_suffix
):
    """Each supported ChemographyKit landscape type should route to the right renderer."""

    landscape_path = tmp_path / f"{landscape_type}.csv"
    table.to_csv(landscape_path, index=False)
    calls = {}

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = renderer_name
        calls["table"] = source_table.copy()
        calls["title"] = title
        calls["kwargs"] = kwargs
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1]})).mark_rect()

    def _fake_write(chart, html_path, png_path):
        calls["html_path"] = html_path
        calls["png_path"] = png_path

    monkeypatch.setattr(gtm_operations, renderer_name, _fake_renderer)
    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", _fake_write)

    agent = SimpleNamespace(session_state={})
    result = gtm_operations.save_gtm_landscape_plot(
        str(landscape_path),
        landscape_type,
        agent=agent,
    )

    assert renderer_name == calls["renderer"]
    assert landscape_type in result.lower()
    assert calls["table"].equals(table)
    assert calls["html_path"].endswith(f"{expected_suffix}.html")
    assert calls["png_path"].endswith(f"{expected_suffix}.png")
    figure = agent.session_state["session_objects"]["figures"]["fig_001"]
    assert (
        figure["figure_kind"]
        == ("gtm_density" if landscape_type == "density" else f"gtm_{landscape_type}")
        or figure["figure_kind"] == f"gtm_activity_{landscape_type}"
    )
    assert figure["renderer"] == "altair"
    assert figure["report_role"] == "inline_static"
    assert figure["paths"]["png_path"].endswith(f"{expected_suffix}.png")


@pytest.mark.parametrize(
    ("landscape_type", "renderer_name", "table", "expected_suffix"),
    [
        (
            "density",
            "plotly_smooth_density_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_density": [1.0, 2.0, 3.0, 4.0],
                }
            ),
            "_plotly_density_landscape",
        ),
        (
            "classification",
            "plotly_discrete_class_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "1_prob": [0.1, 0.2, 0.3, 0.4],
                    "2_prob": [0.9, 0.8, 0.7, 0.6],
                    "1_density": [1.0, 1.0, 1.0, 1.0],
                    "2_density": [2.0, 2.0, 2.0, 2.0],
                }
            ),
            "_plotly_classification_landscape",
        ),
        (
            "regression",
            "plotly_smooth_regression_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_reg_density": [5.0, 6.0, 7.0, 8.0],
                }
            ),
            "_plotly_regression_landscape",
        ),
    ],
)
def test_save_gtm_landscape_plot_dispatches_to_plotly_renderers(
    monkeypatch, tmp_path, landscape_type, renderer_name, table, expected_suffix
):
    """Plotly-enabled ChemographyKit landscapes should use the Plotly renderer set."""

    landscape_path = tmp_path / f"plotly_{landscape_type}.csv"
    table.to_csv(landscape_path, index=False)
    calls = {}

    class _DummyFigure:
        def update_layout(self, **kwargs):
            calls["layout"] = kwargs

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = renderer_name
        calls["table"] = source_table.copy()
        calls["title"] = title
        calls["kwargs"] = kwargs
        return _DummyFigure()

    def _fake_write(fig, html_path, png_path):
        calls["html_path"] = html_path
        calls["png_path"] = png_path
        return True

    monkeypatch.setattr(gtm_operations, renderer_name, _fake_renderer)
    monkeypatch.setattr(gtm_operations, "_write_plotly_outputs", _fake_write)

    result = gtm_operations.save_gtm_landscape_plot(
        str(landscape_path), landscape_type, renderer="plotly"
    )

    assert renderer_name == calls["renderer"]
    assert landscape_type in result.lower()
    assert calls["table"].equals(table)
    assert calls["layout"] == {"width": 600, "height": 600}
    assert calls["html_path"].endswith(f"{expected_suffix}.html")
    assert calls["png_path"].endswith(f"{expected_suffix}.png")

    if landscape_type == "classification":
        assert calls["kwargs"]["first_class_prob_column_name"] == "1_prob"
        assert calls["kwargs"]["second_class_prob_column_name"] == "2_prob"
        assert calls["kwargs"]["first_class_density_column_name"] == "1_density"
        assert calls["kwargs"]["second_class_density_column_name"] == "2_density"


@pytest.mark.parametrize(
    ("landscape_type", "renderer_name", "table"),
    [
        (
            "classification",
            "altair_discrete_class_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "first_class_prob": [0.1, 0.2, 0.3, 0.4],
                    "second_class_prob": [0.9, 0.8, 0.7, 0.6],
                    "first_class_density": [1.0, 1.0, 1.0, 1.0],
                    "second_class_density": [2.0, 2.0, 2.0, 2.0],
                }
            ),
        ),
        (
            "regression",
            "altair_discrete_regression_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_reg_density": [5.0, 6.0, 7.0, 8.0],
                }
            ),
        ),
    ],
)
def test_save_gtm_landscape_plot_altair_overlays_projected_points(
    monkeypatch, tmp_path, landscape_type, renderer_name, table
):
    """Altair activity landscapes should layer projected analog points when provided."""

    landscape_path = tmp_path / f"{landscape_type}.csv"
    overlay_path = tmp_path / "projected_analogs.csv"
    table.to_csv(landscape_path, index=False)
    pd.DataFrame(
        {
            "x": [1.25, 1.75],
            "y": [1.25, 1.75],
            gtm_operations.SMILES_COLUMN: ["CCO", "CCN"],
            "source": ["analogs", "analogs"],
        }
    ).to_csv(overlay_path, index=False)
    calls = {}

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = renderer_name
        calls["source_table"] = source_table.copy()
        calls["renderer_kwargs"] = kwargs
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1]})).mark_rect()

    def _fake_overlay(points_table, num_nodes):
        calls["overlay_table"] = points_table.copy()
        calls["overlay_num_nodes"] = num_nodes
        return alt.Chart(pd.DataFrame({"x": [1.25], "y": [1.25]})).mark_circle(
            color=gtm_operations.PROJECTED_POINTS_COLOR
        )

    monkeypatch.setattr(gtm_operations, renderer_name, _fake_renderer)
    monkeypatch.setattr(gtm_operations, "_build_projected_points_layer", _fake_overlay)
    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", lambda *_args, **_kwargs: None)

    result = gtm_operations.save_gtm_landscape_plot(
        str(landscape_path),
        landscape_type,
        renderer="altair",
        overlay_dataset_file=str(overlay_path),
    )

    assert calls["renderer"] == renderer_name
    assert calls["overlay_table"][gtm_operations.SMILES_COLUMN].tolist() == ["CCO", "CCN"]
    assert calls["overlay_table"]["source"].tolist() == ["analogs", "analogs"]
    assert calls["overlay_num_nodes"] == 4
    assert "projected compound overlay" in result


def test_save_gtm_landscape_plot_altair_adds_marked_node_labels(monkeypatch, tmp_path):
    """Discussed nodes passed as mark_nodes should be added as an Altair label layer."""

    landscape_path = tmp_path / "density.csv"
    table = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": [1, 2, 1, 2],
            "nodes": [0, 1, 2, 3],
            "density": [1.0, 2.0, 3.0, 4.0],
            "filtered_density": [1.0, 2.0, 3.0, 4.0],
        }
    )
    table.to_csv(landscape_path, index=False)
    calls = {}

    def _fake_labels(source_table, mark_nodes):
        calls["label_table"] = source_table.copy()
        calls["mark_nodes"] = mark_nodes
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1], "nodes": [1]})).mark_text()

    monkeypatch.setattr(gtm_operations, "_build_node_labels_layer", _fake_labels)
    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", lambda *_args, **_kwargs: None)

    result = gtm_operations.save_gtm_landscape_plot(
        str(landscape_path),
        "density",
        renderer="altair",
        mark_nodes=[1, 3],
    )

    assert calls["mark_nodes"] == [1, 3]
    assert calls["label_table"].equals(table)
    assert "Altair density landscape saved to S3" in result


@pytest.mark.parametrize(
    ("landscape_type", "renderer_name", "table"),
    [
        (
            "classification",
            "plotly_discrete_class_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "1_prob": [0.1, 0.2, 0.3, 0.4],
                    "2_prob": [0.9, 0.8, 0.7, 0.6],
                    "1_density": [1.0, 1.0, 1.0, 1.0],
                    "2_density": [2.0, 2.0, 2.0, 2.0],
                }
            ),
        ),
        (
            "regression",
            "plotly_smooth_regression_landscape",
            pd.DataFrame(
                {
                    "x": [1, 1, 2, 2],
                    "y": [1, 2, 1, 2],
                    "nodes": [0, 1, 2, 3],
                    "density": [1.0, 2.0, 3.0, 4.0],
                    "filtered_reg_density": [5.0, 6.0, 7.0, 8.0],
                }
            ),
        ),
    ],
)
def test_save_gtm_landscape_plot_plotly_overlays_projected_points(
    monkeypatch, tmp_path, landscape_type, renderer_name, table
):
    """Plotly activity landscapes should add a red projected-analog scatter trace."""

    landscape_path = tmp_path / f"plotly_{landscape_type}.csv"
    overlay_path = tmp_path / "plotly_projected_analogs.csv"
    table.to_csv(landscape_path, index=False)
    pd.DataFrame(
        {
            "x": [1.25, 1.75],
            "y": [1.25, 1.75],
            gtm_operations.SMILES_COLUMN: ["CCO", "CCN"],
            "source": ["analogs", "analogs"],
        }
    ).to_csv(overlay_path, index=False)
    calls = {}

    class _DummyFigure:
        def add_scatter(self, **kwargs):
            calls["scatter"] = kwargs

        def update_layout(self, **kwargs):
            calls["layout"] = kwargs

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = renderer_name
        calls["source_table"] = source_table.copy()
        calls["renderer_kwargs"] = kwargs
        return _DummyFigure()

    monkeypatch.setattr(gtm_operations, renderer_name, _fake_renderer)
    monkeypatch.setattr(gtm_operations, "_write_plotly_outputs", lambda *_args, **_kwargs: True)

    result = gtm_operations.save_gtm_landscape_plot(
        str(landscape_path),
        landscape_type,
        renderer="plotly",
        overlay_dataset_file=str(overlay_path),
    )

    assert calls["renderer"] == renderer_name
    assert calls["scatter"]["x"] == [1.25, 1.75]
    assert calls["scatter"]["y"] == [1.25, 1.75]
    assert calls["scatter"]["marker"]["color"] == gtm_operations.PROJECTED_POINTS_COLOR
    assert calls["scatter"]["marker"]["size"] == gtm_operations.PROJECTED_PLOTLY_POINTS_SIZE
    assert calls["layout"] == {"width": 600, "height": 600}
    assert "projected compound overlay" in result


def test_save_gtm_landscape_plot_plotly_query_is_rejected(tmp_path):
    """Plotly query landscapes are unsupported because ChemographyKit does not expose one."""

    path = tmp_path / "query.csv"
    pd.DataFrame(
        {
            "x": [1],
            "y": [1],
            "nodes": [1],
            "density": [1.0],
            "criteria_satisfied": ["yes"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Plotly landscapes are only available"):
        gtm_operations.save_gtm_landscape_plot(str(path), "query", renderer="plotly")


def test_save_gtm_landscape_plot_plotly_reports_html_only_when_png_backend_missing(
    monkeypatch, tmp_path
):
    """Plotly landscape exports should still succeed when static image export is unavailable."""

    path = tmp_path / "density.csv"
    pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": [1, 2, 1, 2],
            "nodes": [0, 1, 2, 3],
            "density": [1.0, 2.0, 3.0, 4.0],
            "filtered_density": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(path, index=False)

    class _DummyFigure:
        def update_layout(self, **kwargs):
            return None

    monkeypatch.setattr(
        gtm_operations, "plotly_smooth_density_landscape", lambda *_args, **_kwargs: _DummyFigure()
    )
    monkeypatch.setattr(gtm_operations, "_write_plotly_outputs", lambda *_args, **_kwargs: False)

    result = gtm_operations.save_gtm_landscape_plot(str(path), "density", renderer="plotly")

    assert "PNG export was skipped" in result


def test_save_gtm_landscape_plot_altair_classification_accepts_chemographykit_default_columns(
    monkeypatch, tmp_path
):
    """Altair classification rendering should accept ChemographyKit's default *_prob/*_density columns."""

    path = tmp_path / "classification.csv"
    table = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": [1, 2, 1, 2],
            "nodes": [0, 1, 2, 3],
            "density": [1.0, 2.0, 3.0, 4.0],
            "1_prob": [0.1, 0.2, 0.3, 0.4],
            "2_prob": [0.9, 0.8, 0.7, 0.6],
            "1_density": [1.0, 1.0, 1.0, 1.0],
            "2_density": [2.0, 2.0, 2.0, 2.0],
        }
    )
    table.to_csv(path, index=False)
    calls = {}

    def _fake_renderer(source_table, title="", **kwargs):
        calls["kwargs"] = kwargs
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1]})).mark_rect()

    monkeypatch.setattr(gtm_operations, "altair_discrete_class_landscape", _fake_renderer)
    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", lambda *_args, **_kwargs: None)

    gtm_operations.save_gtm_landscape_plot(str(path), "classification")

    assert calls["kwargs"]["first_class_prob_column_name"] == "1_prob"
    assert calls["kwargs"]["second_class_prob_column_name"] == "2_prob"


def test_save_gtm_landscape_plot_validates_required_columns(tmp_path):
    """Landscape CSVs missing ChemographyKit-required columns should fail clearly."""

    invalid_path = tmp_path / "invalid_classification.csv"
    pd.DataFrame(
        {
            "x": [1],
            "y": [1],
            "nodes": [1],
            "density": [1.0],
        }
    ).to_csv(invalid_path, index=False)

    with pytest.raises(ValueError, match="Classification landscape table must include"):
        gtm_operations.save_gtm_landscape_plot(str(invalid_path), "classification")


def test_gtm_toolkit_registers_save_gtm_landscape_plot():
    """The GTM toolkit should expose the generic landscape plotting helper."""

    toolkit = GTMToolkit()
    assert "save_gtm_landscape_plot" in _tool_names(toolkit)


# ---------------------------------------------------------------------------
# create_activity_landscapes renderer dispatch
# ---------------------------------------------------------------------------


def _regression_activity_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": [1, 2, 1, 2],
            "nodes": [0, 1, 2, 3],
            "density": [1.0, 2.0, 3.0, 4.0],
            "filtered_reg_density": [5.0, 6.0, 7.0, 8.0],
        }
    )


def _classification_activity_table() -> pd.DataFrame:
    # Mirrors what class_density_to_table emits for sorted(["active", "inactive"]).
    return pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": [1, 2, 1, 2],
            "nodes": [0, 1, 2, 3],
            "density": [1.0, 2.0, 3.0, 4.0],
            "active_prob": [0.1, 0.2, 0.3, 0.4],
            "inactive_prob": [0.9, 0.8, 0.7, 0.6],
            "active_density": [1.0, 1.0, 1.0, 1.0],
            "inactive_density": [2.0, 2.0, 2.0, 2.0],
        }
    )


def test_detect_activity_landscape_type():
    """_detect_activity_landscape_type picks regression/classification from columns."""

    assert (
        gtm_operations._detect_activity_landscape_type(_regression_activity_table()) == "regression"
    )
    assert (
        gtm_operations._detect_activity_landscape_type(_classification_activity_table())
        == "classification"
    )
    with pytest.raises(ValueError, match="Could not infer activity landscape type"):
        gtm_operations._detect_activity_landscape_type(
            pd.DataFrame({"x": [1], "y": [1], "nodes": [0], "density": [1.0]})
        )


def test_get_activity_column_accepts_user_ic50_units():
    """User potency columns with units are converted to higher-is-better scores."""
    df = pd.DataFrame({"smiles": ["CCO", "CCN"], "IC50_nM": [10.0, 100.0]})

    activity, activity_type = gtm_operations.get_activity_column(df)

    assert activity_type == "regression"
    assert activity.tolist() == pytest.approx([8.0, 7.0])


def test_get_activity_column_accepts_user_activity_labels():
    """User label columns can drive classification landscapes."""
    df = pd.DataFrame({"smiles": ["CCO", "CCN"], "activity": ["active", "inactive"]})

    activity, activity_type = gtm_operations.get_activity_column(df)

    assert activity_type == "classification"
    assert activity.tolist() == ["active", "inactive"]


def test_get_activity_column_requires_units_for_raw_potency():
    """Ambiguous lower-is-better potency columns fail with a useful message."""
    df = pd.DataFrame({"smiles": ["CCO", "CCN"], "IC50": [10.0, 100.0]})

    with pytest.raises(ValueError, match="units could not be inferred"):
        gtm_operations.get_activity_column(df)


def test_raw_threshold_labels_use_only_exact_observations():
    table = pd.DataFrame(
        {
            "molecule_chembl_id": ["same"] * 5 + ["other"],
            "standard_type": ["Inhibition"] * 6,
            "standard_value": [20, 20, 80, 80, 90, 90],
            "standard_units": ["%", "%", "%", "%", "%", "nM"],
            "standard_relation": ["=", "<", ">", "~", None, "="],
        }
    )
    labels = gtm_operations.classify_activity_data(table)
    assert labels is not None
    assert labels.index.equals(table.index)
    assert labels.dropna().to_dict() == {0: "inactive"}


def test_bound_only_landscape_reports_missing_exact_data(monkeypatch):
    table = pd.DataFrame(
        {
            "standard_type": ["IC50"],
            "standard_units": ["nM"],
            "standard_value": [10],
            "standard_relation": ["<"],
        }
    )
    monkeypatch.setattr(
        gtm_operations,
        "data_load_and_prep",
        lambda *args, **kwargs: (None, table, None, np.ones((1, 2))),
    )
    with pytest.raises(ValueError, match="No valid activity data"):
        gtm_operations.preprocess_gtm_activity_data("data.csv", "model.pkl.gz")


def test_create_activity_landscapes_defaults_to_altair(monkeypatch):
    """Without a renderer arg, create_activity_landscapes_tool uses the Altair path."""

    calls = {}

    monkeypatch.setattr(
        gtm_operations,
        "preprocess_gtm_activity_data",
        lambda *_args, **_kwargs: _regression_activity_table(),
    )

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = "altair_discrete_regression_landscape"
        calls["title"] = title
        return alt.Chart(pd.DataFrame({"x": [1], "y": [1]})).mark_rect()

    monkeypatch.setattr(gtm_operations, "altair_discrete_regression_landscape", _fake_renderer)

    def _fake_write(chart, html_path, png_path):
        calls["html_path"] = html_path
        calls["png_path"] = png_path

    monkeypatch.setattr(gtm_operations, "_write_chart_outputs", _fake_write)

    result = gtm_operations.create_activity_landscapes_tool("dataset.csv", "model.pkl.gz")

    assert calls["renderer"] == "altair_discrete_regression_landscape"
    assert "/01_chemical_space/gtm/plots/activity/" in calls["html_path"]
    assert calls["html_path"].endswith("dataset_gtm_activity_landscape_altair_regression.html")
    assert calls["png_path"].endswith("dataset_gtm_activity_landscape_altair_regression.png")
    assert "altair" in result.lower()
    assert "regression" in result.lower()


def test_create_activity_landscapes_plotly_regression(monkeypatch):
    """renderer='plotly' routes to plotly_smooth_regression_landscape."""

    calls = {}

    monkeypatch.setattr(
        gtm_operations,
        "preprocess_gtm_activity_data",
        lambda *_args, **_kwargs: _regression_activity_table(),
    )

    class _DummyFigure:
        def update_layout(self, **kwargs):
            calls["layout"] = kwargs

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = "plotly_smooth_regression_landscape"
        calls["title"] = title
        return _DummyFigure()

    monkeypatch.setattr(gtm_operations, "plotly_smooth_regression_landscape", _fake_renderer)

    def _fake_write(fig, html_path, png_path):
        calls["html_path"] = html_path
        calls["png_path"] = png_path
        return True

    monkeypatch.setattr(gtm_operations, "_write_plotly_outputs", _fake_write)

    result = gtm_operations.create_activity_landscapes_tool(
        "dataset.csv", "model.pkl.gz", renderer="plotly"
    )

    assert calls["renderer"] == "plotly_smooth_regression_landscape"
    assert calls["layout"] == {"width": 600, "height": 600}
    assert "/01_chemical_space/gtm/plots/activity/" in calls["html_path"]
    assert calls["html_path"].endswith("dataset_gtm_activity_landscape_plotly_regression.html")
    assert calls["png_path"].endswith("dataset_gtm_activity_landscape_plotly_regression.png")
    assert "plotly" in result.lower()
    assert "regression" in result.lower()


def test_create_activity_landscapes_plotly_classification_uses_resolved_columns(monkeypatch):
    """Plotly classification dispatch resolves active/inactive columns and derives labels."""

    calls = {}

    monkeypatch.setattr(
        gtm_operations,
        "preprocess_gtm_activity_data",
        lambda *_args, **_kwargs: _classification_activity_table(),
    )

    class _DummyFigure:
        def update_layout(self, **kwargs):
            calls["layout"] = kwargs

    def _fake_renderer(source_table, title="", **kwargs):
        calls["renderer"] = "plotly_discrete_class_landscape"
        calls["title"] = title
        calls["kwargs"] = kwargs
        return _DummyFigure()

    monkeypatch.setattr(gtm_operations, "plotly_discrete_class_landscape", _fake_renderer)
    monkeypatch.setattr(
        gtm_operations,
        "_write_plotly_outputs",
        lambda *_args, **_kwargs: True,
    )

    result = gtm_operations.create_activity_landscapes_tool(
        "dataset.csv", "model.pkl.gz", renderer="plotly"
    )

    kwargs = calls["kwargs"]
    # sorted(["active", "inactive"]) -> "active" first, "inactive" second
    assert kwargs["first_class_prob_column_name"] == "active_prob"
    assert kwargs["second_class_prob_column_name"] == "inactive_prob"
    assert kwargs["first_class_density_column_name"] == "active_density"
    assert kwargs["second_class_density_column_name"] == "inactive_density"
    # _classification_labels fallback derives title-cased labels from the prefix
    assert kwargs["first_class_label"] == "Active"
    assert kwargs["second_class_label"] == "Inactive"
    assert "plotly" in result.lower()
    assert "classification" in result.lower()


def test_create_activity_landscapes_plotly_png_backend_missing(monkeypatch):
    """When the Plotly image backend is missing, return a degraded HTML-only success."""

    monkeypatch.setattr(
        gtm_operations,
        "preprocess_gtm_activity_data",
        lambda *_args, **_kwargs: _regression_activity_table(),
    )

    class _DummyFigure:
        def update_layout(self, **kwargs):
            return None

    monkeypatch.setattr(
        gtm_operations,
        "plotly_smooth_regression_landscape",
        lambda *_args, **_kwargs: _DummyFigure(),
    )
    monkeypatch.setattr(gtm_operations, "_write_plotly_outputs", lambda *_args, **_kwargs: False)

    result = gtm_operations.create_activity_landscapes_tool(
        "dataset.csv", "model.pkl.gz", renderer="plotly"
    )

    assert "PNG export was skipped" in result


def test_create_activity_landscapes_rejects_invalid_renderer():
    """Unknown renderers are rejected by _normalize_landscape_renderer."""

    with pytest.raises(ValueError, match="Unsupported renderer"):
        gtm_operations.create_activity_landscapes_tool(
            "dataset.csv", "model.pkl.gz", renderer="foo"
        )


def test_gtm_toolkit_create_activity_landscapes_forwards_renderer(monkeypatch):
    """GTMToolkit.create_activity_landscapes forwards renderer and stores the landscape."""

    captured = {}

    def _fake_resolve(gtm_model, *, agent=None, use_default=False, descriptor_type=None):
        return "resolved/model.pkl.gz"

    def _fake_artifact(
        dataset,
        gtm_model,
        *,
        node_threshold,
        chart_width,
        chart_height,
        renderer,
        descriptor_type=None,
        agent=None,
    ):
        captured["dataset"] = dataset
        captured["gtm_model"] = gtm_model
        captured["renderer"] = renderer
        return gtm_operations.ActivityLandscapeArtifact(
            table=_regression_activity_table(),
            landscape_type="regression",
            renderer=renderer,
            csv_path="s3://session/model_regression.csv",
            html_path="s3://session/landscape.html",
            png_path="s3://session/landscape.png",
            png_written=True,
        )

    monkeypatch.setattr(gtm_operations, "resolve_gtm_model_path", _fake_resolve)
    monkeypatch.setattr(gtm_operations, "create_activity_landscape_artifact", _fake_artifact)

    toolkit = GTMToolkit()
    result = toolkit.create_activity_landscapes(
        "dataset.csv",
        gtm_model="ignored.pkl.gz",
        renderer="plotly",
    )

    assert captured["renderer"] == "plotly"
    assert captured["gtm_model"] == "resolved/model.pkl.gz"
    assert "Data CSV" in result
    assert "regression" in toolkit._gtm_data.activity_landscapes


def test_resolve_gtm_model_path_raises_when_no_source_available(monkeypatch, tmp_path):
    """When every resolution strategy fails, raise a clear FileNotFoundError.

    Guards against regressing to the old behavior of silently returning the
    default cache *directory*, which downstream code would then mangle into a
    bogus ``<cache>/gtm.pkl.gz`` path and surface a confusing file-not-found
    error far from the real cause.
    """

    empty_cache = tmp_path / "empty_gtm_cache"
    monkeypatch.setattr(gtm_operations, "DEFAULT_GTM_CHEMBED_MODEL_PATH", str(empty_cache))

    fake_hf = ModuleType("huggingface_hub")

    def _fail_download(**_kwargs):
        raise RuntimeError("404 Repository Not Found")

    fake_hf.snapshot_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    with pytest.raises(FileNotFoundError) as exc_info:
        gtm_operations.resolve_gtm_model_path(use_default=True)

    message = str(exc_info.value)
    assert "Could not resolve a default GTM model" in message
    assert str(empty_cache) in message
    assert "404 Repository Not Found" in message
    assert gtm_operations.HUGGINGFACE_GTM_CHEMBED_REPO in message


def test_resolve_gtm_model_path_prefers_current_session_map_over_default(monkeypatch):
    """A session-selected GTM must win over the default-map fallback."""

    agent = SimpleNamespace(
        session_state={
            gtm_operations.SESSION_MAP_TYPE_KEY: gtm_operations.DEFAULT_MAP_VALUE,
            gtm_operations.SESSION_GTM_MODEL_PATH_KEY: "session/current_map.pkl.gz",
        }
    )

    monkeypatch.setattr(gtm_operations, "DEFAULT_GTM_CHEMBED_MODEL_PATH", "/should/not/be/used")

    resolved = gtm_operations.resolve_gtm_model_path(agent=agent, use_default=True)

    assert resolved == "session/current_map.pkl.gz"


def test_resolve_gtm_model_path_uses_default_when_default_map_session_has_no_current_map(
    monkeypatch, tmp_path
):
    """Default-map sessions should still fall back to the default model when empty."""

    default_dir = tmp_path / "gtm_cache"
    default_dir.mkdir()
    default_model = default_dir / "default.pkl.gz"
    default_model.write_text("placeholder")
    monkeypatch.setattr(gtm_operations, "DEFAULT_GTM_CHEMBED_MODEL_PATH", str(default_dir))
    monkeypatch.setattr(gtm_operations, "load_gtm_model", lambda _path: object())

    agent = SimpleNamespace(
        session_state={gtm_operations.SESSION_MAP_TYPE_KEY: gtm_operations.DEFAULT_MAP_VALUE}
    )

    resolved = gtm_operations.resolve_gtm_model_path(agent=agent)

    assert resolved == str(default_model)


def test_resolve_gtm_model_path_skips_corrupt_cached_model(monkeypatch, tmp_path):
    """A corrupt cache entry must not shadow a loadable downloaded model."""

    default_dir = tmp_path / "gtm_cache"
    default_dir.mkdir()
    corrupt_model = default_dir / "corrupt.pkl"
    corrupt_model.write_text("not a pickle")
    downloaded_model = default_dir / "downloaded.pkl.gz"
    monkeypatch.setattr(gtm_operations, "DEFAULT_GTM_CHEMBED_MODEL_PATH", str(default_dir))

    def _load_model(path):
        if Path(path) == corrupt_model:
            raise ValueError("invalid pickle")
        return object()

    monkeypatch.setattr(gtm_operations, "load_gtm_model", _load_model)
    fake_hf = ModuleType("huggingface_hub")

    def _download(**_kwargs):
        downloaded_model.write_bytes(b"valid fixture")
        return str(default_dir)

    fake_hf.snapshot_download = _download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    resolved = gtm_operations.resolve_gtm_model_path(use_default=True)

    assert resolved == str(downloaded_model)


def test_load_gtm_model_only_prefers_current_session_model_over_use_default(monkeypatch):
    """Explicit use_default should not displace the GTM already active in the session."""

    session_model = object()
    agent = SimpleNamespace(
        session_state={
            gtm_operations.SESSION_MAP_TYPE_KEY: gtm_operations.DEFAULT_MAP_VALUE,
            gtm_operations.SESSION_GTM_MODEL_KEY: session_model,
            gtm_operations.SESSION_GTM_MODEL_PATH_KEY: "session/current_map.pkl.gz",
        }
    )

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("default/model resolution should not run when session GTM exists")

    monkeypatch.setattr(gtm_operations, "resolve_gtm_model_path", _unexpected)
    monkeypatch.setattr(gtm_operations, "load_gtm_model", _unexpected)

    toolkit = GTMToolkit()
    result = toolkit.load_gtm_model_only(agent=agent, use_default=True)

    assert toolkit._gtm_data.gtm is session_model
    assert "session/current_map.pkl.gz" in result


@pytest.mark.parametrize(("size", "effective_k"), [(0, 0), (1, 0), (2, 1), (10, 9), (11, 10)])
def test_node_density_and_quality_at_population_boundaries(size, effective_k):
    # All records reside in the first node. An empty node never has a quality of zero.
    resps = np.zeros((size, 4))
    resps[:, 0] = 1.0
    coords = gtm_operations.calculate_latent_coords(resps, correction=True, return_node=True)
    density, quality = gtm_operations._density_quality_tables(
        SimpleNamespace(num_nodes=4), np.arange(size)[:, None], resps, coords
    )
    assert density.attrs["population"] == size
    assert density.attrs["requested_k"] == 10
    assert quality.attrs["effective_k"] == effective_k
    assert density["density"].sum() == size
    if size == 0:
        assert density.empty and quality.empty
        return
    assert density["quality_missing"].tolist() == [size == 1, True, True, True]
    assert density["quality_percent"].isna().equals(density["quality_missing"])
    assert quality["filtered_reg_density"].isna().equals(density["quality_missing"])
    if size > 1:
        # At k=n-1 the entire set of other records is the neighborhood, even at coincident points.
        assert density["quality_percent"].iloc[0] == 100


def test_ties_at_neighbor_boundary_remain_unavailable_and_density_is_preserved():
    n = 12
    model = SimpleNamespace(num_nodes=4)
    resps = np.full((n, 4), 0.25)
    coords = gtm_operations.calculate_latent_coords(resps, correction=True, return_node=True)
    density, _ = gtm_operations._density_quality_tables(model, np.arange(n)[:, None], resps, coords)
    assert density["density"].sum() == n
    assert density["quality_missing"].all()
    assert density["quality_population"].eq(0).all()
    # Here each nearest neighbor is well-defined, and no high/low pair coincides.
    high = np.array([0, 1, 4, 5])[:, None]
    low = np.array([0, 4, 1, 5])[:, None]
    scores = gtm_operations.calculate_nn_preservation_per_sample(high, low, 1)
    np.testing.assert_array_equal(scores, np.zeros(4))


@pytest.fixture
def small_reference_gtm():
    import torch

    # Fit and project with the actual library, using supplied descriptors to keep the test offline.
    vectors = torch.tensor(
        [[0.0, 0.0, 0.2], [0.0, 1.0, -0.1], [1.0, 0.0, 0.4], [1.0, 1.0, 0.1]], dtype=torch.float64
    )
    model = gtm_operations.GTM(
        num_nodes=4,
        num_basis_functions=4,
        basis_width=1.0,
        reg_coeff=0.1,
        device="cpu",
        standardize=False,
        max_iter=2,
    )
    model.fit(vectors)
    return model


def test_ten_row_density_plot_persists_figure_and_matching_node_data(
    tmp_path, monkeypatch, small_reference_gtm
):
    import json

    dataset = tmp_path / "small.csv"
    smiles = ["C", "CC", "CCC", "CCCC", "CCO", "CO", "CCCO", "CCOC", "CNC", "CCN"]
    pd.DataFrame(
        {
            "smi": smiles,
            "chembed_embedding": [json.dumps([i / 10, 1 - i / 10, i % 3 / 10]) for i in range(10)],
        }
    ).to_csv(dataset, index=False)
    monkeypatch.setattr(gtm_operations, "load_gtm_model", lambda _path: small_reference_gtm)
    monkeypatch.setattr(gtm_operations.S3, "open", _local_s3_open_factory(tmp_path))
    agent = SimpleNamespace(session_state={})
    result = gtm_operations.save_gtm_plot(
        str(dataset), "small.pkl", descriptor_type="chembed", agent=agent
    )
    assert "Node data:" in result
    figure = next(iter(agent.session_state["session_objects"]["figures"].values()))
    paths = {k: tmp_path / Path(v).name for k, v in figure["paths"].items()}
    table = pd.read_csv(paths["source_table_path"])
    assert np.isclose(table["density"].sum(), 10)
    assert table["requested_k"].eq(10).all() and table["effective_k"].eq(9).all()
    assert table["population"].eq(10).all() and table["quality_population"].eq(10).all()
    assert table["density_units"].eq("sum of responsibilities").all()
    assert table["quality_missing"].equals(table["quality_percent"].isna())
    assert "effective k=9" in figure["caption_facts"][-1]
    assert figure["neighborhood_quality"]["effective_k"] == 9
    assert paths["png_path"].read_bytes().startswith(b"\x89PNG")
    html = paths["html_path"].read_text()
    for legend in (
        "requested k=10",
        "effective k=9",
        "sum of responsibilities",
        "Blank quality = unavailable",
    ):
        assert legend in html
    reloaded = gtm_operations.load_and_prepare_gtm_data_with_model(
        str(dataset), "small.pkl", small_reference_gtm, descriptor_type="chembed"
    )
    np.testing.assert_allclose(reloaded.source["density"], table["density"])
    assert reloaded.source_NB.attrs["effective_k"] == 9


@pytest.mark.parametrize("smiles", [[], ["bogus-structure"]])
def test_empty_and_invalid_datasets_have_explicit_empty_map(
    smiles, tmp_path, monkeypatch, small_reference_gtm
):
    path = tmp_path / "empty.csv"
    pd.DataFrame({"smi": smiles}).to_csv(path, index=False)
    monkeypatch.setattr(gtm_operations, "load_gtm_model", lambda _path: small_reference_gtm)
    for result in (gtm_operations.load_gtm_density_matrix, gtm_operations.save_gtm_plot):
        assert "zero valid input rows" in result(str(path), "small.pkl", descriptor_type="morgan")
    prepared = gtm_operations.load_and_prepare_gtm_data(str(path), "small.pkl")
    assert prepared.source.empty and prepared.source_mols.empty
    assert prepared.node_lookup_by_coords.empty


@pytest.mark.parametrize("size", [0, 1, 10])
def test_latent_projection_uses_same_empty_and_small_map_semantics(size, small_reference_gtm):
    from sklearn.preprocessing import StandardScaler

    features = np.arange(33, dtype=float).reshape(11, 3) / 30
    scaler = StandardScaler().fit(features)
    result = gtm_operations.populate_gtm_data_from_latent_vectors(
        features[:size], small_reference_gtm, scaler
    )
    assert np.isclose(result.source["density"].sum(), size)
    assert result.source_NB.attrs["effective_k"] == max(0, min(10, size - 1))
    if size == 1:
        assert result.source["quality_missing"].all()
