"""Bounded standalone export of bootstrap_phases_v1; no scientific payload reads."""

import html
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

# Reuse G's established finite-number, clock-refusal and overlap arithmetic.
from .dashboard.performance_timeline import interval
from .dashboard.performance_timeline import number as _number
from .dashboard.performance_timeline import union_seconds as interval_union
from .performance_trace import FORMAT
from .runtime_performance import MAX_RUNTIME_BYTES, RUNTIME_SLOTS, load_cumulative


def _record(path: Path) -> dict[str, Any]:
    """Validate one bounded wire before including it in a report."""
    from chipiron.bootstrap.integrity import require

    require(
        not any(parent.is_symlink() for parent in (path, *path.parents)),
        "symlinked evidence",
    )
    with path.open("rb") as stream:
        raw = stream.read(MAX_RUNTIME_BYTES + 1)
    require(len(raw) <= MAX_RUNTIME_BYTES, "oversized record")
    value = json.loads(raw)
    require(
        isinstance(value, dict) and value.get("format") == FORMAT,
        "unknown phase format",
    )
    require(
        isinstance(value.get("phases"), list)
        and isinstance(value.get("aggregates"), dict),
        "invalid phase containers",
    )
    assert isinstance(value, dict)
    value["evidence_path"] = str(path)
    return value


def load_traces(directory: Path) -> dict[str, Any]:
    """Read only 256 known ring slots of at most 16 KiB; refuse linked evidence."""
    records, warnings = [], []
    root = directory / "pipeline" / "performance" / "runtime"
    for slot in range(RUNTIME_SLOTS):
        path = root / f"trace-{slot}.json"
        try:
            records.append(_record(path))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            warnings.append(f"{path.name}: {type(exc).__name__}")
    if not records:
        warnings.append("No retained phase records; costs and coverage are unmeasured.")
    cumulative, gaps = load_cumulative(directory)
    summary = summarize(records, [*warnings, *gaps])
    summary["cumulative"] = cumulative
    return summary


def summarize(
    records: list[dict[str, Any]], warnings: list[str] | None = None
) -> dict[str, Any]:
    """Keep process/session timelines independent; expose partial evidence honestly."""
    warnings = list(warnings or [])
    timeline, checkpoints, resources, throughput = [], [], [], []
    costs: dict[str, dict[str, float]] = {}
    aligned: dict[str, list[tuple[float, float]]] = {}
    barriers, failures = [], []
    for record in records:
        worker = str(record.get("worker", "unknown"))
        process = str(record.get("process_identity", "unknown"))
        session = str(record.get("session_id", "unknown"))
        invocation = str(record.get("invocation_id", "unknown"))
        anchor = _number(record.get("unix_anchor_s"))
        failure = record.get("failure")
        if isinstance(failure, dict):
            failures.append({
                "invocation": invocation,
                "worker": worker,
                "outcome": record.get("outcome"),
                "origin": failure.get("origin"),
                "type": failure.get("type"),
                "traceback": failure.get("traceback"),
                "commit_certainty": "unmeasured; consult existing scientific authority",
            })
        total = record.get("total", {})
        duration = _number(total.get("elapsed_s")) if isinstance(total, dict) else None
        end_anchor = record.get("clock_end")
        anchor_mono = _number(record.get("monotonic_anchor_s"))
        placed_root = None
        if isinstance(end_anchor, dict) and anchor_mono is not None:
            end_mono = _number(end_anchor.get("monotonic_s"))
            placed_root = interval({
                "started_unix_s": anchor,
                "finished_unix_s": end_anchor.get("unix_s"),
                "elapsed_s": None if end_mono is None else end_mono - anchor_mono,
            })
        elif isinstance(total, dict):
            placed_root = interval(total)
        placement_valid = placed_root is not None
        if not placement_valid:
            warnings.append(
                f"{invocation}: wall placement missing/inconsistent; monotonic costs retained"
            )
        if (
            record.get("outcome") != "completed"
            or record.get("dropped_rows")
            or record.get("observer_errors")
            or record.get("dropped_aggregate_keys")
        ):
            warnings.append(
                f"{invocation}: {record.get('outcome')}, dropped={record.get('dropped_rows', 0)}, observer_errors={record.get('observer_errors', 0)}"
            )
        if duration is None or anchor is None:
            warnings.append(
                f"{invocation}: root resources unavailable; explicit phase anchors may remain usable"
            )
        if placed_root is not None:
            # This is an observational Unix alignment, never authenticated active
            # time. Split sessions and boots; never bridge restart gaps.
            # Unknown boots are isolated by process identity, never guessed.
            clock_group = session + ":" + str(record.get("boot_id") or process)
            aligned.setdefault(clock_group, []).append(placed_root)
        if isinstance(total, dict):
            resources.append({
                "worker": worker,
                "invocation": invocation,
                "cpu_s": total.get("cpu_s"),
                "rss_peak_mb": total.get("process_peak_rss_mb"),
                "source_identity": record.get("source_identity"),
                "experiment_id": record.get("experiment_id"),
                "session_id": session,
                "boot_id": record.get("boot_id"),
                "cumulative_budget_offset_s": record.get("cumulative_budget_offset_s"),
                "io_delta": record.get("io_delta"),
                "hash_inventory": record.get("hash_inventory"),
                "counters": record.get("counters", {}),
            })
        phases = record.get("phases", [])
        if not isinstance(phases, list):
            continue
        before = None
        for row in phases[:64]:
            if not isinstance(row, dict):
                warnings.append(f"{invocation}: malformed phase row")
                continue
            if str(row.get("event", "")).startswith("checkpoint."):
                observed = {
                    **row,
                    "worker": worker,
                    "process": process,
                    "session": session,
                }
                requested = _number(row.get("requested"))
                point = _number(row.get("start_s"))
                mono_anchor = _number(record.get("monotonic_anchor_s"))
                observed["drain_observed_s"] = (
                    None
                    if row.get("event") != "checkpoint.park"
                    or requested is None
                    or point is None
                    or mono_anchor is None
                    else max(0.0, mono_anchor + point - requested)
                )
                barriers.append(observed)
            if row.get("event") == "growth.before":
                before = _number(row.get("nodes"))
            if row.get("event") == "growth.after" and before is not None:
                nodes = _number(row.get("nodes"))
                expansion = _number(row.get("expansion_s"))
                throughput.append({
                    "worker": worker,
                    "nodes": nodes,
                    "added": None if nodes is None else nodes - before,
                    "search_s": expansion,
                    "nodes_per_s": (nodes - before) / expansion
                    if nodes is not None and expansion is not None and expansion > 0
                    else None,
                })
            start, elapsed = _number(row.get("start_s")), _number(row.get("elapsed_s"))
            if start is None or elapsed is None or start < 0 or elapsed < 0:
                continue
            self_s = _number(row.get("self_s"))
            if self_s is None or not 0 <= self_s <= elapsed + 1e-6:
                warnings.append(f"{invocation}: invalid self duration")
                continue
            item = {
                **row,
                "worker": worker,
                "invocation": invocation,
                "process": process,
                "session": session,
                "unix_start_s": None
                if anchor is None or not placement_valid
                else anchor + start,
                "measurement_id": invocation + ":" + str(row.get("id", "unidentified")),
                "parent_id": None
                if row.get("parent") is None
                else invocation + ":" + str(row["parent"]),
                "sources": [record.get("evidence_path", "in-memory fixture")],
                "evidence_status": "failed"
                if row.get("outcome") == "failed"
                else "observed; scientific acceptance unverified",
                "phase_clock_valid": placement_valid,
            }
            timeline.append(item)
            if str(row.get("phase", "")).startswith("checkpoint."):
                checkpoints.append(item)
        aggregates = record.get("aggregates", {})
        if isinstance(aggregates, dict):
            for name, value in list(aggregates.items())[:128]:
                if not isinstance(value, dict):
                    continue
                cost = costs.setdefault(
                    name,
                    {
                        "calls": 0.0,
                        "inclusive_s": 0.0,
                        "self_s": 0.0,
                        "cpu_s": 0.0,
                        "failures": 0.0,
                    },
                )
                for key in cost:
                    number = _number(value.get(key))
                    if number is not None and number >= 0:
                        cost[key] += number
    timeline.sort(key=lambda row: (row["session"], row["invocation"], row["start_s"]))
    checkpoints.sort(key=lambda row: (row["invocation"], row["start_s"]))
    unions = {key: interval_union(intervals) for key, intervals in aligned.items()}
    return {
        "format": FORMAT,
        "records": len(records),
        "warnings": warnings,
        "timeline": timeline,
        "costs": costs,
        "checkpoints": checkpoints,
        "barriers": barriers,
        "failures": failures,
        "resources": resources,
        "throughput": throughput,
        "aligned_observed_union_s_by_session_boot": unions,
        "interpretation": "Union of retained invocation intervals under approximate Unix alignment, not causal critical path or continuous experiment active time. Costs are sums of process intervals; nested inclusive/CPU costs must not be added. Self time includes uninstrumented work/wait/observer overhead. No evidence is not zero cost. Ring history is partial.",
    }


def _table(rows: list[dict[str, Any]], keys: list[str]) -> str:
    def cell(value: object) -> str:
        if value is None:
            return "unmeasured"
        if isinstance(value, float):
            return f"{value:,.6f}"
        if isinstance(value, (dict, list)):
            value = json.dumps(value, sort_keys=True)
        return html.escape(str(value))

    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{html.escape(key)}</th>" for key in keys)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{cell(row.get(key))}</td>" for key in keys) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def render_html(summary: dict[str, Any]) -> str:
    """Render a portable report with no scripts, external resources or dashboard UI."""
    timeline = summary["timeline"]
    placed = [row for row in timeline if row["unix_start_s"] is not None]
    left = min((row["unix_start_s"] for row in placed), default=0)
    span = (
        max(
            (row["unix_start_s"] + row["elapsed_s"] - left for row in placed), default=1
        )
        or 1
    )
    bars = []
    for row in placed[:512]:
        offset = 100 * (row["unix_start_s"] - left) / span
        width = max(0.08, 100 * row["elapsed_s"] / span)
        label = html.escape(
            f"{row['worker']} · {row.get('phase')} · {row['elapsed_s']:.6f}s · {row.get('outcome')}"
        )
        bars.append(
            f'<div class="lane"><span>{label}</span><div class="track"><i style="margin-left:{offset:.4f}%;width:{width:.4f}%"></i></div></div>'
        )
    costs = [{"phase": name, **values} for name, values in summary["costs"].items()]
    costs.sort(key=lambda row: row["self_s"], reverse=True)
    warnings = "".join(
        f"<li>{html.escape(warning)}</li>" for warning in summary["warnings"]
    )
    operations = summary.get("operations", {})
    runtime_rows = (
        operations.get("timeline", []) if isinstance(operations, dict) else []
    )
    runtime_section = _table(
        runtime_rows,
        [
            "Stage",
            "Worker",
            "Wait reason",
            "Elapsed (s)",
            "Wait (s)",
            "Held (s)",
            "Evidence status",
            "Clock quality",
        ],
    )
    cumulative_section = _table(
        summary.get("cumulative", []),
        ["worker", "counts", "counters", "aggregates", "boundaries", "scope"],
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Bootstrap performance report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;background:#f4f6f9;color:#162338;margin:0}}main{{max-width:1200px;margin:auto;padding:32px}}h1{{font-size:2rem}}h2{{margin-top:32px}}.card{{background:white;padding:20px;border:1px solid #dce3ed;border-radius:10px;margin:16px 0}}.note{{color:#4b5c72}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #e1e7ef;vertical-align:top}}th{{background:#edf2f8}}.lane{{font-size:12px;margin:8px 0}}.track{{background:#e8edf4;height:9px}}i{{display:block;background:#2d6c9e;height:9px}}code{{overflow-wrap:anywhere}}</style>
<main><h1>Bootstrap performance</h1><p class="note">Bounded observational evidence · {FORMAT} · {summary["records"]} retained invocations</p>
<div class="card"><strong>Interpretation and uncertainty</strong><p>{html.escape(summary["interpretation"])}</p><p>Physical IO counters cover the current process only; cached logical reads and storage reads differ. CPU includes process threads, not waiting children. CUDA completion is unverified. Failed publication is an attempted cost, never evidence of a committed root.</p><ul>{warnings or "<li>No collector warning in retained records; retention can still omit history.</li>"}</ul></div>
<h2>Worker timeline</h2><p class="note">Approximate wall-clock alignment; sessions and process identities are in the tables. No interpolation across missing intervals. First512 spans shown.</p><div class="card">{"".join(bars) or "No complete phase intervals."}</div>
<h2>Dominant costs</h2><p class="note">Seconds summed over retained invocations; inclusive and CPU columns overlap with children. Self excludes observed synchronous children only.</p>{_table(costs, ["phase", "calls", "inclusive_s", "self_s", "cpu_s", "failures"])}
<h2>Barrier and worker drain observations</h2>{_table(summary["barriers"], ["session", "event", "role", "phase", "reason", "barrier_id", "drain_observed_s"])}
<h2>Checkpoint waterfall</h2><p class="note">Nested intervals, ordered per invocation. Draining requires barrier/park events; absent phases remain unmeasured.</p>{_table(summary["checkpoints"], ["invocation", "phase", "parent", "start_s", "elapsed_s", "self_s", "outcome"])}
<h2>Original failure diagnostics</h2>{_table(summary.get("failures", []), ["invocation", "worker", "origin", "type", "traceback", "commit_certainty"])}
<h2>Throughput and cost versus size</h2>{_table(summary["throughput"], ["worker", "nodes", "added", "search_s", "nodes_per_s"])}
<h2>Existing worker lifecycle, waits and ownership</h2><p class="note">Optional existing Operations reader via --trace-dir. Empty means unavailable/unrequested; wait decisions and IPC handoff intervals do not establish idle CPU or network latency. Original reader warnings and diagnostics remain in JSON.</p>{runtime_section}
<h2>Accepted graph snapshots</h2><p class="note">Bounded point history. Active and charged time require established owner evidence; counts are not search operations. Restart segments remain separate.</p>{_table(operations.get("graph_history", []) if isinstance(operations, dict) else [], ["kind", "incarnation", "revision", "generation", "nodes", "observed_utc", "active_elapsed_s", "charged_elapsed_s", "checkpoint_path", "evidence_status"])}
<h2>Resources and repeated work</h2>{_table(summary["resources"], ["worker", "invocation", "cpu_s", "rss_peak_mb", "io_delta", "hash_inventory", "counters"])}
<p class="note">Compare hash.logical_bytes with retained unique path/inode/content bytes only when inventory saturation is false. These describe successful instrumented hashing, not all reads or allocated disk usage. Repeated authentication is an opportunity to investigate, not proof it is safe to remove.</p><h2>Cumulative observed totals</h2>{cumulative_section}</main></html>"""
