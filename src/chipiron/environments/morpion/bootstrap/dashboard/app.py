"""Compose a lazy five-page Streamlit operator interface."""

import sys
from dataclasses import replace
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

from .navigation import PAGES, REFRESH_OPTIONS, refresh_seconds, selected_page
from .theme import apply_theme, family_brand
from .view_model import load_dashboard_snapshot


class MissingStreamlitDashboardDependencyError(RuntimeError):
    """Explain the opt-in dashboard extra when it is unavailable."""

    def __init__(self) -> None:
        """Give the canonical install command."""
        super().__init__(
            "Dashboard support is not installed. Install: pip install 'chipiron[dashboard]'"
        )


def _get_streamlit() -> Any:
    """Keep the dashboard extra out of core imports."""
    try:
        return import_module("streamlit")
    except ModuleNotFoundError as exc:
        raise MissingStreamlitDashboardDependencyError from exc


def run_dashboard_app(work_dir: Path, runtime_root: Path | None = None) -> None:
    """Route only the active page; auto-refresh never evaluates hidden pages."""
    st = _get_streamlit()
    st.set_page_config(
        page_title="Chipiron · Morpion research",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme(st)
    state_key = "bootstrap_operator_page"
    st.session_state[state_key] = selected_page(st.session_state.get(state_key))
    page = st.radio(
        "Research views",
        PAGES,
        key=state_key,
        horizontal=True,
        label_visibility="collapsed",
    )
    with st.sidebar:
        family_brand(st)
        st.divider()
        time_mode = st.radio(
            "Experiment time",
            ("Observation order", "Experiment budget", "Active elapsed", "Wall time"),
            key="experiment_time_mode",
            help="Experiment budget excludes interruptions using retained supervisor receipts. Estimated display positions are labelled; Active elapsed keeps only exact offsets. Wall time retains calendar gaps.",
        )
        st.caption(
            "One shared view and range across pages. Recorded Paris dates stay visible."
        )
        st.divider()
        st.caption("WORKSPACE")
        st.write(work_dir.name)
        with st.expander("Full path"):
            st.code(str(work_dir))
        with st.expander("Dashboard implementation"):
            package = distribution("chipiron")
            st.write("Source module")
            st.code(str(Path(__file__).resolve()))
            st.write("Interpreter")
            st.code(sys.executable)
            st.write(f"Installed distribution: chipiron {package.version}")
            st.code(str(package.locate_file("chipiron")))
            st.caption(
                "The source module above identifies the displayed implementation. The installed distribution may supply an older dependency donor; it is not the displayed source when launched from the checkout."
            )
        if runtime_root is not None:
            st.caption("Associated runtime")
            st.code(str(runtime_root))
        if st.button("Refresh", width="stretch"):
            st.rerun()
        choice = st.selectbox(
            "Auto refresh",
            REFRESH_OPTIONS,
            index=2 if page == "Overview" else 0,
            key=f"operator_refresh_{page}",
        )
        if page == "Tree":
            st.caption(
                "Manual by default. A changed checkpoint requires explicit loading; navigation reuses the current index."
            )
        st.divider()
        st.caption(
            "Observations come from saved artifacts. Unknown is shown when evidence is unavailable."
        )
    renderer = import_module(f"{__package__}.pages.{page.lower()}").render

    def render_page() -> None:
        snapshot = load_dashboard_snapshot(
            work_dir, runtime_root, record_only=page == "Record"
        )
        credit = {}
        if page in {"Overview", "Operations"} and snapshot.status != "clean-time-ended":
            from .performance_evidence import EvidenceReader
            from .recovery_evidence import load_recovery_credit

            reader = EvidenceReader(work_dir, [])
            key = f"dashboard_recovery_credit:{work_dir.resolve()}"
            if reader.authority == snapshot.run_state:
                credit = load_recovery_credit(
                    reader, snapshot.config, previous=st.session_state.get(key)
                )
            else:
                credit = {
                    "status": "unknown",
                    "reason": "Selected checkpoint changed; refresh to reread.",
                }
            st.session_state[key] = credit
        renderer(st, replace(snapshot, time_mode=time_mode, recovery_credit=credit))

    st.fragment(render_page, run_every=refresh_seconds(page, choice))()


__all__ = ["run_dashboard_app"]
