"""Small saved replay witnesses, explicitly separate from source certification.

The leaderboard is already ranked by its producer. Its first matching entry is
an all-time saved preview, never evidence of current snapshot membership or of
that snapshot's export-order tie winner. No scientific reader is imported here.
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

MAX_WITNESS_BYTES = 64 * 1024
MAX_LEADERBOARD_BYTES = 1024 * 1024
MAX_MOVES = 1000
CACHE_SLOTS = 8
CACHE_VERSION = 1


@dataclass(frozen=True)
class PreparedReplay:
    """One legal replay, rendered once with move-tagged SVG elements."""

    svg: str
    board_text: str
    variant: str
    moves_since_start: int
    total_points: int
    terminal: bool
    fingerprint: str
    payload_json: str
    reconstruction_seconds: float
    rendering_seconds: float


@dataclass(frozen=True)
class SavedReplay:
    """Saved provenance is descriptive; only an explicit reader can certify now."""

    replay: PreparedReplay
    generation: int | None
    cycle_index: int | None
    timestamp_utc: str
    source: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_integer(value: object) -> bool:
    """Accept integer metadata without accepting JSON booleans as integers."""
    return isinstance(value, int) and not isinstance(value, bool)


def require_unchanged_source(before: str | None, after: str | None) -> None:
    """Withhold verification if the authority changed while opening the source."""
    _require(
        before == after, "Source changed during verification. Refresh before retrying."
    )


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(variant: str, payload: object) -> str:
    """Verify the existing record_status fingerprint wire format without ML imports."""
    raw = _json({"variant": variant, "state_ref_payload": payload}).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=8)
def prepare_replay(payload_json: str) -> PreparedReplay:
    """Apply each saved delta exactly once using Atomheart's public legal codec."""
    from atomheart.games.morpion import MorpionDynamics, Variant, initial_state
    from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

    from chipiron.displays.morpion_svg_adapter import MorpionSvgAdapter
    from chipiron.environments.morpion.morpion_display import (
        MorpionDisplayPayload,
        MorpionNumberedPointDisplay,
    )

    started = perf_counter()
    _require(len(payload_json.encode()) <= MAX_WITNESS_BYTES, "Replay is too large.")
    payload = json.loads(payload_json)
    codec = MorpionStateCheckpointCodec()
    if isinstance(payload, dict):
        state = initial_state(Variant(payload["variant"]))
        moves = payload["played_moves"]
    else:
        _require(
            isinstance(payload, list) and len(payload) == 2, "Invalid replay pair."
        )
        state = codec.load_state_ref((payload[0], ()))
        moves = payload[1]
    _require(
        isinstance(moves, list) and len(moves) <= MAX_MOVES, "Invalid replay moves."
    )
    initial_points = state.points
    point_moves = {point: 0 for point in initial_points}
    segment_moves = {}
    numbered = []
    for index, move in enumerate(moves, 1):
        child = codec.load_child_from_delta(parent_state=state, delta_ref=move)
        added = child.points - state.points
        segments = child.used_unit_segments - state.used_unit_segments
        _require(len(added) == 1 and len(segments) == 4, "Invalid replay geometry.")
        point = next(iter(added))
        point_moves[point] = index
        segment_moves.update(dict.fromkeys(segments, index))
        numbered.append(MorpionNumberedPointDisplay(move_index=index, point=point))
        state = child
    _require(len(initial_points) == 36, "Replay must start from the Greek cross.")
    terminal = MorpionDynamics().is_terminal_state(state)
    reconstruction_seconds = perf_counter() - started
    started = perf_counter()
    display = MorpionDisplayPayload(
        variant=state.variant.value,
        moves=state.moves,
        point_count=len(state.points),
        points=tuple(sorted(state.points)),
        segments=tuple(sorted(state.used_unit_segments)),
        unique_legal_moves=(),
        all_legal_moves=(),
        is_terminal=terminal,
        numbered_added_points=tuple(numbered),
    )
    adapter = MorpionSvgAdapter()
    position = adapter.position_from_update(state_tag=0, adapter_payload=display)
    root = ET.fromstring(adapter.render_svg(position, 720, margin=8).svg_bytes)
    # Annotate the shared renderer's ordered geometry, rather than duplicate its
    # transform/style. Strict zips fail visibly if the rendering contract changes.
    ns = "{http://www.w3.org/2000/svg}"
    for element, segment in zip(
        root.findall(f"{ns}line"), display.segments, strict=True
    ):
        element.set("data-move", str(segment_moves[segment]))
    circles = root.findall(f"{ns}circle")
    for element, point in zip(
        circles[: len(display.points)], display.points, strict=True
    ):
        element.set("data-move", str(point_moves[point]))
    for index, element in enumerate(circles[len(display.points) :], 1):
        element.set("data-move", str(index))
    texts = root.findall(f"{ns}text")
    texts[1].set("data-replay-meta", "true")
    texts[2].set("data-replay-status", "true")
    for element, numbered_point in zip(texts[3:], numbered, strict=True):
        element.set("data-move", str(numbered_point.move_index))
    # Default namespaces avoid prefixed SVG tags when embedded as HTML.
    for element in root.iter():
        element.tag = element.tag.removeprefix(ns)
    root.set("xmlns", ns[1:-1])
    return PreparedReplay(
        svg=ET.tostring(root, encoding="unicode"),
        board_text=state.pprint(),
        variant=state.variant.value,
        moves_since_start=state.moves,
        total_points=len(state.points),
        terminal=terminal,
        fingerprint=_fingerprint(state.variant.value, payload),
        payload_json=payload_json,
        reconstruction_seconds=reconstruction_seconds,
        rendering_seconds=perf_counter() - started,
    )


def _saved_entry(entry: object, work_dir: Path, generation: object) -> SavedReplay:
    _require(isinstance(entry, dict), "Invalid saved record entry.")
    entry = cast("dict[str, Any]", entry)
    _require(entry.get("variant") == "5T", "Saved record variant is not 5T.")
    _require(
        isinstance(entry.get("run_work_dir"), str)
        and Path(entry["run_work_dir"]).resolve() == work_dir.resolve(),
        "Saved record belongs to a different run.",
    )
    for field in ("generation", "cycle_index", "moves_since_start", "total_points"):
        _require(
            _is_integer(entry.get(field)) and entry[field] >= 0, f"Invalid {field}."
        )
    _require(_is_integer(generation), "Current run generation is unavailable.")
    _require(
        entry["generation"] <= generation, "Saved record is from a future generation."
    )
    _require(
        entry.get("is_exact") is True
        and entry.get("is_terminal") is True
        and entry.get("source") == "certified_terminal_leaf",
        "Saved record lacks strict terminal/exact provenance.",
    )
    _require(
        isinstance(entry.get("timestamp_utc"), str) and bool(entry["timestamp_utc"]),
        "Missing record timestamp.",
    )
    payload = entry["state_ref_payload"]
    _require(
        entry.get("state_fingerprint") == _fingerprint("5T", payload),
        "Saved record fingerprint mismatch.",
    )
    replay = prepare_replay(_json(payload))
    _require(
        replay.variant == "5T"
        and replay.moves_since_start == entry["moves_since_start"]
        and replay.total_points == entry["total_points"]
        and replay.terminal,
        "Saved record replay does not match its score or terminal claim.",
    )
    return SavedReplay(
        replay,
        entry["generation"],
        entry["cycle_index"],
        entry["timestamp_utc"],
        "leaderboard.jsonl",
    )


def load_leaderboard_replay(work_dir: Path, generation: object) -> SavedReplay | None:
    """Read only the first matching persisted entry, preserving producer tie order.

    A malformed matching entry is an error, not permission to silently promote a
    lower-ranked record. Incomplete trailing entries cannot affect this preview.
    """
    path = work_dir / "leaderboard.jsonl"
    try:
        with path.open("rb") as stream:
            consumed = 0
            while line := stream.readline(MAX_WITNESS_BYTES + 1):
                consumed += len(line)
                _require(
                    len(line) <= MAX_WITNESS_BYTES
                    and consumed <= MAX_LEADERBOARD_BYTES,
                    "Leaderboard exceeds the preview read limit.",
                )
                if not line.strip():
                    continue
                entry = json.loads(line)
                _require(isinstance(entry, dict), "Invalid leaderboard entry.")
                if entry.get("variant") == "5T":
                    return _saved_entry(entry, work_dir, generation)
    except FileNotFoundError:
        return None
    return None


def authority_identity(
    work_dir: Path, run_state: Mapping[str, Any], event: Mapping[str, Any]
) -> str:
    """Detect run/generation changes even when no compact descriptor is available."""
    return hashlib.sha256(
        _json([str(work_dir.resolve()), run_state, event]).encode()
    ).hexdigest()


def source_identity(
    work_dir: Path, run_state: Mapping[str, Any], event: Mapping[str, Any]
) -> str | None:
    """Bind previews to small source descriptors; this does NOT verify tree bytes.

    Flat historical exports exceeding the bound cannot have a restart cache.
    Full current certification always uses the existing authenticated reader.
    """
    artifacts = event.get("artifacts")
    path_value = run_state.get("latest_tree_snapshot_path") or (
        artifacts.get("tree_snapshot_path") if isinstance(artifacts, dict) else None
    )
    if not isinstance(path_value, str):
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = work_dir / path
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_LEADERBOARD_BYTES + 1)
    except OSError:
        return None
    if len(raw) > MAX_LEADERBOARD_BYTES:
        return None
    # Includes full saved authority to invalidate same-path run replacement and
    # generation changes. Mutable shard changes still require explicit verification.
    identity = _json([
        str(work_dir.resolve()),
        run_state,
        event.get("artifacts"),
        str(path.resolve()),
        hashlib.sha256(raw).hexdigest(),
    ])
    return hashlib.sha256(identity.encode()).hexdigest()


def _cache_path(work_dir: Path) -> Path:
    root = (
        Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        / "chipiron"
        / "record-replay-v1"
    )
    _require(
        not root.resolve().is_relative_to(work_dir.resolve()),
        "Replay cache must be outside the scientific run.",
    )
    slot = (
        int(hashlib.sha256(str(work_dir.resolve()).encode()).hexdigest(), 16)
        % CACHE_SLOTS
    )
    return root / f"slot-{slot}.json"


def save_replay_preview(
    work_dir: Path, identity: str | None, saved: SavedReplay
) -> None:
    """Keep at most eight small external witnesses; never cache certification."""
    if identity is None:
        return
    body = {
        "version": CACHE_VERSION,
        "identity": identity,
        "run": str(work_dir.resolve()),
        "payload": json.loads(saved.replay.payload_json),
        "fingerprint": saved.replay.fingerprint,
        "generation": saved.generation,
        "cycle_index": saved.cycle_index,
        "timestamp_utc": saved.timestamp_utc,
    }
    data = _json({
        "body": body,
        "sha256": hashlib.sha256(_json(body).encode()).hexdigest(),
    })
    _require(len(data.encode()) <= MAX_WITNESS_BYTES, "Replay cache exceeds its bound.")
    path = _cache_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed slots and fixed pending names bound crash leftovers too. The lock
    # serializes writers only; readers see an old or new complete JSON envelope.
    try:
        import fcntl
    except ImportError as exc:
        message = "Persistent replay previews require local file locking."
        raise OSError(message) from exc
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temporary = path.with_suffix(".pending")
        try:
            temporary.write_text(data, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_replay_preview(work_dir: Path, identity: str | None) -> SavedReplay | None:
    """Reject corrupt/stale restart caches; a hit is still only a saved preview."""
    if identity is None:
        return None
    try:
        with _cache_path(work_dir).open("rb") as stream:
            raw = stream.read(MAX_WITNESS_BYTES + 1)
        _require(len(raw) <= MAX_WITNESS_BYTES, "Oversized replay cache.")
        envelope = json.loads(raw)
        body = envelope["body"]
        _require(
            envelope["sha256"] == hashlib.sha256(_json(body).encode()).hexdigest(),
            "Corrupt replay cache.",
        )
        _require(
            body["version"] == CACHE_VERSION
            and body["identity"] == identity
            and body["run"] == str(work_dir.resolve()),
            "Stale replay cache.",
        )
        replay = prepare_replay(_json(body["payload"]))
        _require(
            replay.fingerprint == body["fingerprint"], "Corrupt cached fingerprint."
        )
        _require(
            (body["generation"] is None or _is_integer(body["generation"]))
            and (body["cycle_index"] is None or _is_integer(body["cycle_index"]))
            and isinstance(body["timestamp_utc"], str),
            "Invalid cached provenance.",
        )
        return SavedReplay(
            replay,
            body["generation"],
            body["cycle_index"],
            body["timestamp_utc"],
            "external replay cache",
        )
    except OSError, ValueError, TypeError, KeyError, RecursionError:
        return None


@lru_cache(maxsize=1)
def _component() -> Any:
    components = import_module("streamlit.components.v1")

    return components.declare_component(
        "morpion_record_replay",
        path=str(Path(__file__).with_name("record_replay_frontend")),
    )


def render_prepared_replay(replay: PreparedReplay, identity: str) -> None:
    """Send one prepared SVG; navigation and playback never send component values."""
    _component()(
        svg=replay.svg,
        total=replay.moves_since_start,
        variant=replay.variant,
        terminal=replay.terminal,
        identity=identity,
        key="morpion_record_replay",
        default=None,
    )
