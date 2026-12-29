"""Small centralized visual system, using owned classes and stable test IDs."""

from base64 import b64encode
from datetime import UTC, datetime
from functools import lru_cache
from html import escape
from importlib.resources import files
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from .view_model import display, number, timestamp

if TYPE_CHECKING:
    from .view_model import BootstrapDashboardSnapshot

PALETTE = {
    "green": "#006756",
    "amber": "#ab4b1f",
    "blue": "#24617a",
    "muted": "#516961",
    "focus": "#ff682d",
}
CSS = """
<style>
:root { --operator-ink:#13352f; --operator-muted:#516961; --operator-border:#dce1d5; }
[data-testid="stAppViewContainer"] { background:#f8f6ef; color:var(--operator-ink); font-family:'DM Sans',sans-serif; font-variant-numeric:tabular-nums; }
[data-testid="stMainBlockContainer"] { padding:4.2rem 2rem 2rem; max-width:1420px; }
[data-testid="stSidebar"] { background:#f0f0e7; border-right:1px solid var(--operator-border); }
[data-testid="stMetric"] { background:#fffefa; border:1px solid var(--operator-border); border-radius:16px; padding:16px 18px; min-height:110px; }
[data-testid="stMetricValue"] { font-family:'DM Mono',monospace; font-size:1.55rem; line-height:1.4; color:var(--operator-ink); }
[data-testid="stMetricValue"] * { white-space:normal !important; overflow-wrap:anywhere; text-overflow:clip !important; }
[data-testid="stMetricLabel"] * { font-size:14px !important; white-space:normal !important; overflow-wrap:normal !important; word-break:normal !important; text-overflow:clip !important; }
[data-testid="stMetricLabel"] { color:var(--operator-muted); }
[data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] { background:#fffefa; border-radius:16px; }
h1,h2,h3 { font-family:Manrope,sans-serif !important; letter-spacing:-.025em; color:var(--operator-ink); }
h2 { font-size:1.5rem !important; } h3 { font-size:1.2rem !important; }
.operator-eyebrow { font-size:12px; letter-spacing:.12em; font-weight:700; color:#006756; text-transform:uppercase; margin:0 0 7px; }
.operator-header { display:flex; align-items:center; justify-content:space-between; gap:24px; margin:12px 0 16px; }
.operator-header h1 { font-size:34px; line-height:1.2; margin:0 0 10px; }
.operator-meta {color:var(--operator-muted);font-size:14px;line-height:1.6;margin:0;}
.operator-subtitle { color:var(--operator-muted); font-size:16px; overflow-wrap:anywhere; }
.operator-guide { display:flex; gap:14px; align-items:center; max-width:290px; color:var(--operator-muted); font-size:14px; }
.operator-guide img { width:82px; height:82px; object-fit:contain; }
.operator-guide strong { color:var(--operator-ink); display:block; }
.operator-brand { display:flex; align-items:center; gap:12px; font-family:Manrope,sans-serif; font-size:24px; font-weight:700; color:var(--operator-ink); }
.operator-brand img { width:45px; height:52px; }
.operator-pill { display:inline-block; padding:6px 12px; border-radius:20px; background:#e9ede9; color:#384f45; font-size:12px; font-weight:700; margin-top:12px; }
.operator-pill.completed,.operator-pill.clean-time-ended,.operator-pill.running { background:#deece4; color:#245b52; }
.operator-pill.prepared { background:#e7edf2; color:#345778; }
.operator-pill.failed { background:#f3e5e2; color:#963f34; }
.operator-workers { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:8px 0 12px; }
.operator-worker { border-left:2px solid #c4cfc7; padding:4px 12px; }
.operator-worker strong { font-size:14px; font-weight:700; }
.operator-worker span,.operator-worker small { color:var(--operator-muted); font-size:14px; }
.operator-worker small { display:block; margin-top:3px; }
.operator-note { color:var(--operator-muted); font-size:14px; padding:14px 0; }
.operator-selected { border-left:4px solid #ff682d; padding-left:12px; margin:0 0 16px; }
.operator-selected strong::before { content:'● '; color:#ab4b1f; }
button:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible,input:focus-visible {outline:3px solid #ab4b1f !important;outline-offset:3px;}
[data-testid="stAppViewContainer"] p,[data-testid="stAppViewContainer"] label,[data-testid="stAppViewContainer"] button {font-family:'DM Sans',sans-serif;}
[data-testid="stMain"] [role="radiogroup"] {gap:8px;}
[data-testid="stMain"] [role="radiogroup"] label {padding:8px 12px;border-radius:12px;min-height:44px;}
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked) {background:#deece4;color:#13352f;box-shadow:inset 0 -3px #006756;}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {background:#006756;border-color:#006756;}
button[kind="primary"] {background:#006756;border-color:#006756;color:#fffefa;}
button { min-height:44px; }
.operator-pill.stopped,.operator-pill.paused,.operator-pill.interrupted {background:#fff0e8;color:#843219;}
@media(max-width:1150px) { .operator-header h1 {font-size:28px;} .operator-workers {grid-template-columns:repeat(2,1fr);} }
@media(max-width:640px) {
 [data-testid="stMainBlockContainer"] {padding:4.2rem .85rem 1rem;}
 .operator-header {align-items:flex-start;gap:12px;flex-direction:column;}
 .operator-guide img {width:48px;height:48px;}
 .operator-guide {max-width:none;}
 .operator-workers {grid-template-columns:repeat(2,minmax(0,1fr));}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap;gap:.6rem;}
 [data-testid="stColumn"] {min-width:100% !important;flex:1 1 100% !important;}
 [data-testid="stMetricValue"] {font-size:1.4rem;}
}
@media(prefers-reduced-motion:reduce) { *,*::before,*::after {scroll-behavior:auto !important;animation:none !important;transition:none !important;} }
@media(forced-colors:active) { .operator-selected {border-color:Highlight;} .operator-pill,[data-testid="stMetric"] {border:1px solid CanvasText;} }
</style>
"""


@lru_cache(maxsize=12)
def asset_url(relative: str) -> str:
    """Embed packaged artwork and fonts once, without network or run-file reads."""
    resource = files("chipiron.data").joinpath("visual_identity", relative)
    media = "image/svg+xml" if relative.endswith(".svg") else "font/ttf"
    return f"data:{media};base64," + b64encode(resource.read_bytes()).decode("ascii")


def family_brand(st: Any) -> None:
    """Give the local research console the same quiet family signature."""
    st.html(
        '<div class="operator-brand">'
        f'<img alt="" src="{asset_url("brand/Chipiron.svg")}">Chipiron</div>'
    )
    st.caption("RESEARCH · MORPION SOLITAIRE")


def apply_theme(st: Any) -> None:
    """Apply one maintained stylesheet without remote resources."""
    fonts = (
        ("DM Sans", "DMSans_400Regular.ttf", 400),
        ("DM Sans", "DMSans_700Bold.ttf", 700),
        ("Manrope", "Manrope_700Bold.ttf", 700),
        ("DM Mono", "DMMono_400Regular.ttf", 400),
    )
    declarations = "".join(
        f"@font-face{{font-family:'{name}';src:url('{asset_url('fonts/' + filename)}') format('truetype');font-weight:{weight};font-display:swap;}}"
        for name, filename, weight in fonts
    )
    st.html("<style>" + declarations + "</style>" + CSS)


def page_header(
    st: Any, snapshot: BootstrapDashboardSnapshot, title: str, subtitle: str
) -> None:
    """Keep identity, lifecycle evidence and freshness visible on every page."""
    label = (
        "Completed · experiment budget exhausted"
        if snapshot.status == "clean-time-ended"
        else "Failure recorded · recovery uncertain"
        if snapshot.status != "running"
        and snapshot.live_progress.get("phase") == "FAILED"
        else snapshot.status
    )
    guide, role = {
        "Tree inspector": ("Anemone", "Explore saved search possibilities."),
        "Evaluator": ("Coral", "Understand estimates and their evidence."),
        "Operations": ("Parsley", "Understand settings and resource limits."),
        "Record replay": ("Atomheart", "Explore the rules, one legal move at a time."),
    }.get(title, ("Chipiron", "Your companion in a scientific games laboratory."))
    st.html(
        '<div class="operator-header"><div><div class="operator-eyebrow">Research / Morpion solitaire</div>'
        f'<h1>{escape(title)}</h1><div class="operator-subtitle">{escape(subtitle)}</div>'
        f'<span class="operator-pill {escape(snapshot.status)}">{escape(label)}</span></div>'
        f'<div class="operator-guide"><img alt="" src="{asset_url("brand/" + guide + ".svg")}">'
        f"<div><strong>{escape(guide)}</strong>{escape(role)}</div></div></div>"
    )
    zone = ZoneInfo("Europe/Paris")
    observed = timestamp(snapshot.updated_at)
    observed_label = (
        observed.astimezone(zone).strftime("%d %b %Y %H:%M:%S %Z")
        if observed
        else "date unavailable"
    )
    checked = datetime.now(UTC).astimezone(zone).strftime("%d %b %Y %H:%M:%S %Z")
    saved_seconds = number(snapshot.run_state.get("last_save_unix_s"))
    try:
        saved_label = (
            datetime
            .fromtimestamp(saved_seconds, UTC)
            .astimezone(zone)
            .strftime("%d %b %Y %H:%M:%S %Z")
            if saved_seconds is not None
            else "unavailable"
        )
    except ValueError, OverflowError, OSError:
        saved_label = "unavailable"
    from .timeline_view import timeline_status

    status = timeline_status(snapshot)
    st.html(
        f'<div class="operator-meta"><strong>Run: {escape(snapshot.work_dir.name)}</strong><br>'
        f"Durable save: {escape(saved_label)} · Last dated artifact: {escape(observed_label)}<br>Checked: {escape(checked)}</div>"
    )
    st.caption(status.split(" · ", 1)[0] + " · Exact clocks, gaps and sources below.")
    with st.expander("Workspace and evidence details"):
        st.caption(status)
        st.code(str(snapshot.work_dir))
        st.write(snapshot.status_detail)
        for error in snapshot.errors:
            st.warning(error)


def metric_row(st: Any, values: list[tuple[str, object]]) -> None:
    """Render exact, consistently formatted values with native metric semantics."""
    widths = [1.8 if label == "Active evaluator" else 1 for label, _ in values]
    for column, (label, value) in zip(st.columns(widths), values, strict=True):
        column.metric(label, display(value), help=f"{label}: {display(value)}")


def worker_strip(
    st: Any, snapshot: BootstrapDashboardSnapshot, *, details: bool = False
) -> None:
    """Never use an optimistic color as a substitute for liveness evidence."""
    rows = "".join(
        f'<div class="operator-worker"><strong>{escape(worker.name)}</strong> '
        f"<span>· {escape(worker.state)}</span><small>{escape(worker.detail) if details else 'Details under Operations'}</small></div>"
        for worker in snapshot.workers
    )
    st.html(f'<div class="operator-workers">{rows}</div>')
