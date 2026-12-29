"""Family presentation keeps selected observations and scientific meanings intact."""

from datetime import UTC, datetime, timedelta

from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
    observation_change,
)
from chipiron.environments.morpion.bootstrap.dashboard.theme import asset_url


def test_b3_example_counts_are_differences_not_search_operations() -> None:
    """The supplied five-count example excludes unpublished work and overhead."""
    start = datetime(2026, 12, 28, tzinfo=UTC)
    rows = [
        {
            "value": nodes,
            "time": index,
            "observed_at": (start + timedelta(seconds=seconds)).isoformat(),
        }
        for index, (nodes, seconds) in enumerate(
            zip(
                (1, 109847, 154950, 163888, 171074),
                (0, 10000, 20000, 32945, 36000),
                strict=True,
            )
        )
    ]
    changed = observation_change(rows, 4)
    assert changed["difference"] == 7186
    assert changed["interval_seconds"] == 3055
    assert changed["interval_kind"] == "Recorded wall interval · includes any gaps"
    assert observation_change(rows, 0)["difference"] is None


def test_graph_comparison_preserves_zero_recovery_and_branch_boundaries() -> None:
    """A different ancestry cannot become the baseline; no date means no duration."""
    rows = [
        {"time": 1, "value": 10},
        {"time": 2, "value": 900, "branch": "rolled-back"},
        {"time": 3, "value": 10},
        {"time": 4, "value": 5},
    ]
    assert observation_change(rows, 1)["difference"] is None
    unchanged = observation_change(rows, 2)
    assert unchanged["difference"] == 0
    assert unchanged["interval_seconds"] is None
    assert observation_change(rows, 3)["difference"] == -5


def test_budget_display_difference_is_explicitly_estimated() -> None:
    """Undated supervisor placements must not turn into measured work time."""
    rows = [
        {"time": 1, "value": 10, "axis_mode": "Experiment budget"},
        {"time": 2, "value": 11, "axis_mode": "Experiment budget"},
    ]
    result = observation_change(rows, 1)
    assert result["interval_seconds"] == 3600
    assert "Estimated" in str(result["interval_kind"])
    assert "not measured work" in str(result["interval_kind"])
    rows[0]["position_kind"] = "Observation order"
    assert observation_change(rows, 1)["interval_seconds"] is None


def test_family_artwork_and_fonts_use_local_package_resources() -> None:
    """Every dashboard illustration and font is available offline and in wheels."""
    for name in ("Chipiron", "Anemone", "Coral", "Atomheart", "Parsley"):
        assert asset_url(f"brand/{name}.svg").startswith("data:image/svg+xml;base64,")
    for name in (
        "DMSans_400Regular",
        "DMSans_700Bold",
        "Manrope_700Bold",
        "DMMono_400Regular",
    ):
        assert asset_url(f"fonts/{name}.ttf").startswith("data:font/ttf;base64,")


def test_selected_count_links_chart_and_card_without_loading_a_checkpoint() -> None:
    """Native keyboard selection updates the same measured point and card."""
    import json

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        "from types import SimpleNamespace\n"
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import render_tree_growth\n"
        "import streamlit as st\n"
        "data = SimpleNamespace(work_dir=Path('/not-a-run'), time_mode='Observation order', "
        "scientific_history={'graph': ({'time': '2026-01-01T00:00:00Z', 'nodes': 5, 'source': 'saved-a'}, "
        "{'time': '2026-01-01T00:01:00Z', 'nodes': 8, 'source': 'saved-b'})}, "
        "training_history=(), history=(), training={}, record={})\n"
        "if st.checkbox('Include earlier observation'):\n"
        "    data.scientific_history['graph'] = ({'time': '2025-12-31T23:59:00Z', 'nodes': 1, 'source': 'earlier'},) + data.scientific_history['graph']\n"
        "render_tree_growth(st, data)",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert app.metric[0].value == "8"
    assert app.metric[1].value == "3"
    assert app.metric[2].value == "60"
    app.selectbox(key="graph-observation:/not-a-run").select_index(0).run()
    assert not app.exception
    assert app.metric[0].value == "5"
    assert app.metric[1].value == "unknown"
    marker = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][-1]
    assert marker["name"] == "Selected observation"
    assert marker["marker"]["color"] == "#ff682d"
    assert marker["y"] == [5]
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.metric[0].value == "5"
    assert app.metric[1].value == "4"


def test_one_dated_tree_count_explains_missing_line_without_inventing_history() -> None:
    """A sparse real count is shown on a useful scale beside explicit missing dates."""
    import json

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        "from types import SimpleNamespace\n"
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import render_tree_growth\n"
        "import streamlit as st\n"
        "data = SimpleNamespace(work_dir=Path('/not-a-run'), time_mode='Observation order', "
        "scientific_history={'graph': ({'time': '2026-01-01T00:00:00Z', 'nodes': 105584, 'source': 'root'}, "
        "{'time': None, 'nodes': 59217, 'source': 'old-manifest'})}, "
        "training_history=(), history=(), training={}, record={})\n"
        "render_tree_growth(st, data)",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert "Only one dated tree-size observation" in app.info[0].value
    figure = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert figure["data"][0]["y"] == [105584]
    assert figure["data"][0]["mode"] == "lines+markers"
    assert figure["layout"]["yaxis"]["rangemode"] == "tozero"
    assert app.metric[1].value == "unknown"
    assert any(
        item.label == "1 counts without measurement dates" and item.proto.expanded
        for item in app.expander
    )


def test_saving_graph_status_separates_observation_publication_and_charge() -> None:
    """Saving is visible without promoting a candidate or inventing a clock."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        "from types import SimpleNamespace\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import render_growth_status\n"
        "import streamlit as st\n"
        "incarnation = 'other' if st.checkbox('Different incarnation') else 'same'\n"
        "data = SimpleNamespace(status='running', tree_nodes=115774, generation=160, recovery_credit={}, "
        "run_state={'metadata': {'live_checkpoint_v1': {'incarnation': 'same'}}}, "
        "live_progress={'phase': 'SAVING', 'incarnation': incarnation, 'revision': 1878, 'generation': 160, 'nodes': 128934}, "
        "scientific_history={'timeline': ({'event': 'Latest native credit observation · not finalized', "
        "'consumed_seconds': 12371, 'authorized_seconds': 36000, 'remaining_seconds': 23629},)})\n"
        "render_growth_status(st, data)",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert "SAVING" in app.markdown[0].value
    assert "publication must complete" in app.info[0].value
    assert [metric.value for metric in app.metric] == ["128,934", "115,774", "13,160"]
    captions = "\n".join(item.value for item in app.caption)
    assert "Measurement date/freshness: unknown" in captions
    assert "Native charge observed: 12,371 seconds" in captions
    assert "not finalized accounting" in captions
    assert not app.get("plotly_chart")
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.metric[2].value == "unknown"
