"""Immediate legal witnesses, independent of graph acceptance and recovery.

Only the Growth owner calls ``observe``. A witness certifies a legally replayable
trajectory, including nonterminal prefixes; it is not an optimality certificate
or evidence of membership in any recovered graph. Nothing here feeds search.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from chipiron.bootstrap.artifact_io import atomic_json, sync_checkpoint

if TYPE_CHECKING:
    from atomheart.games.morpion.state import MorpionState

NAMESPACE = "record_archive_v1"
MAX_WITNESS_BYTES = 64 * 1024
MAX_MOVES = 1000


class RecordPreservationError(RuntimeError):
    """Fatal discovery failure after structural mutation; never admission refusal."""


@dataclass(frozen=True, slots=True)
class RecordOrigin:
    """Actual discovery identity, never an assertion of durable graph membership."""

    incarnation: str
    logical_generation: int
    node_id: str
    source_identity: str
    model_identity: str
    producer_identity: str
    configuration_sha256: str


@dataclass(frozen=True, slots=True)
class ArchivedRecord:
    """An independently checked historical discovery; membership stays unverified."""

    path: Path
    run_id: str
    origin: RecordOrigin
    moves_since_start: int
    total_points: int
    is_terminal: bool
    state_fingerprint: str
    state_ref_payload: object
    witness_sha256: str
    graph_membership: Literal["unverified"] = "unverified"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _integer(value: object, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _origin(value: dict[str, Any]) -> RecordOrigin:
    origin = RecordOrigin(**value)
    _require(_integer(origin.logical_generation), "Invalid logical generation.")
    for key, item in asdict(origin).items():
        if key != "logical_generation":
            _require(
                isinstance(item, str) and 0 < len(item) <= 1024,
                f"Invalid record origin {key}.",
            )
    _require(
        len(origin.configuration_sha256) == 64
        and all(c in "0123456789abcdef" for c in origin.configuration_sha256),
        "Invalid record configuration hash.",
    )
    return origin


def _verified(path: Path, value: dict[str, Any], run_id: str) -> ArchivedRecord:
    """Reapply the complete legal history without any graph/model dependency."""
    from atomheart.games.morpion import MorpionDynamics
    from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

    body = value["record"]
    _require(isinstance(body, dict), "Invalid archived record body.")
    _require(value.get("sha256") == _digest(body), "Record witness hash mismatch.")
    _require(
        body.get("schema") == NAMESPACE
        and body.get("run_id") == run_id
        and body.get("variant") == "5T"
        and body.get("initial_pattern") == "greek_cross"
        and body.get("certificate") == "legal_trajectory"
        and body.get("replay_order") == "atomheart_codec_legal_order",
        "Record witness identity mismatch.",
    )
    moves, points = body["moves_since_start"], body["total_points"]
    _require(
        _integer(moves, minimum=1)
        and moves <= MAX_MOVES
        and _integer(points)
        and points == moves + 36,
        "Invalid record score.",
    )
    payload = body["state_ref_payload"]
    _require(
        isinstance(payload, list)
        and len(payload) == 2
        and _integer(payload[0])
        and payload[0] == 0
        and isinstance(payload[1], list)
        and len(payload[1]) == moves
        and all(_integer(move) for move in payload[1]),
        "Invalid compact legal trajectory.",
    )
    state = MorpionStateCheckpointCodec().load_state_ref(payload)
    _require(
        state.variant.value == "5T"
        and state.moves == moves
        and len(state.points) == points
        and isinstance(body["is_terminal"], bool)
        and body["is_terminal"] == MorpionDynamics().is_terminal_state(state),
        "Record replay differs from its declared geometry/terminal status.",
    )
    fingerprint = "sha256:" + _digest({
        "variant": "5T",
        "state_ref_payload": payload,
    })
    _require(body["state_fingerprint"] == fingerprint, "Record state hash mismatch.")
    timestamp = datetime.fromisoformat(body["timestamp_utc"])
    _require(timestamp.utcoffset() is not None, "Missing record timestamp timezone.")
    return ArchivedRecord(
        path=path,
        run_id=run_id,
        origin=_origin(body["origin"]),
        moves_since_start=moves,
        total_points=points,
        is_terminal=body["is_terminal"],
        state_fingerprint=fingerprint,
        state_ref_payload=payload,
        witness_sha256=value["sha256"],
    )


def read_record_witness(path: Path, *, run_id: str) -> ArchivedRecord:
    """Read and legally verify a bounded standalone witness, even after rollback."""
    _require(not path.is_symlink() and path.is_file(), "Invalid witness file.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_WITNESS_BYTES + 1)
    _require(len(raw) <= MAX_WITNESS_BYTES, "Record witness exceeds size limit.")
    value = json.loads(raw)
    _require(isinstance(value, dict), "Invalid record envelope.")
    return _verified(path, value, run_id)


class RecordArchive:
    """Single Growth owner's strict all-time record archive, never graph authority.

    Construct only after fencing a previous owner. Existing files are checked and
    synchronized before trusting their high-water score. Exceptions are fatal to
    the owner: do not swallow them and continue search or acknowledge preservation.
    """

    def __init__(self, work_dir: Path, *, run_id: str) -> None:
        """Recover only this compact archive, independent of the scientific cut."""
        _require(isinstance(run_id, str) and 0 < len(run_id) <= 1024, "Invalid run ID.")
        self.directory = work_dir / NAMESPACE
        self.run_id = run_id
        self.best_moves = 0
        self._failed = False
        _require(work_dir.is_dir(), "Record archive requires an existing workspace.")
        _require(not self.directory.is_symlink(), "Record archive must not be a link.")
        self.directory.mkdir(exist_ok=True)
        for path in sorted(self.directory.glob("*.json")):
            record = read_record_witness(path, run_id=run_id)
            _require(
                path.name == f"{record.moves_since_start:06d}.json"
                and record.moves_since_start > self.best_moves,
                "Invalid archived record order.",
            )
            self.best_moves = record.moves_since_start
        # Includes directory and workspace fsync: newly created directory entries
        # and a previous failed acknowledgement must become durable as well.
        sync_checkpoint(self.directory)

    def observe(
        self, state: MorpionState, *, origin: RecordOrigin
    ) -> ArchivedRecord | None:
        """Preserve a strict legal improvement synchronously before search proceeds."""
        from atomheart.games.morpion import MorpionDynamics
        from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

        try:
            _require(not self._failed, "Record preservation failed; stop this owner.")
            _require(state.variant.value == "5T", "Record archive requires Morpion 5T.")
            _require(
                _integer(state.moves) and state.moves <= MAX_MOVES,
                "Invalid move count.",
            )
            if state.moves <= self.best_moves:
                return None
            checked_origin = _origin(asdict(origin))
            codec = MorpionStateCheckpointCodec()
            payload = codec.dump_state_ref(state)
            # The codec derives one legal order from Morpion's move-set state.
            # Do not falsely claim this reconstructs the native RNG/search path.
            replayed = codec.load_state_ref(payload)
            _require(replayed == state, "Witness does not reconstruct discovery.")
            body = {
                "schema": NAMESPACE,
                "run_id": self.run_id,
                "variant": "5T",
                "initial_pattern": "greek_cross",
                "certificate": "legal_trajectory",
                "replay_order": "atomheart_codec_legal_order",
                "moves_since_start": state.moves,
                "total_points": len(state.points),
                "is_terminal": MorpionDynamics().is_terminal_state(state),
                "state_ref_payload": payload,
                "state_fingerprint": "sha256:"
                + _digest({"variant": "5T", "state_ref_payload": payload}),
                "origin": asdict(checked_origin),
                "timestamp_utc": datetime.now(UTC).isoformat(),
            }
            value = {"record": body, "sha256": _digest(body)}
            _require(
                len(json.dumps(value, indent=2, sort_keys=True).encode()) + 1
                <= MAX_WITNESS_BYTES,
                "Record witness exceeds size limit.",
            )
            path = self.directory / f"{state.moves:06d}.json"
            _require(
                not path.exists() and not path.is_symlink(), "Record writer conflict."
            )
            atomic_json(path, value)
            self.best_moves = state.moves
            return read_record_witness(path, run_id=self.run_id)
        except Exception as exc:
            self._failed = True
            message = "Record preservation failed; stop this owner."
            raise RecordPreservationError(message) from exc
        except BaseException:
            self._failed = True
            raise
