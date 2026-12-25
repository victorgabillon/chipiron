"""Bounded disk memoization of raw predictions, never of EMA/tree values."""

import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .generation_publication_io import require

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class PredictionCache:
    """One producer writes; identity includes tensors, inference policy and node."""

    def __init__(self, path: Path, *, max_bytes: int) -> None:
        """Open bounded durable storage for this producer's raw predictions."""
        path.parent.mkdir(parents=True, exist_ok=True)
        require(not path.is_symlink(), "Prediction cache cannot be a symlink.")
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA synchronous=FULL")
        page_size = int(self.connection.execute("PRAGMA page_size").fetchone()[0])
        self.connection.execute(
            f"PRAGMA max_page_count={max(1, max_bytes // page_size)}"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS predictions ("
            "observation TEXT NOT NULL, node TEXT NOT NULL, input TEXT NOT NULL, "
            "value REAL NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(observation,node)) WITHOUT ROWID"
        )
        self.connection.commit()

    @staticmethod
    def input_digest(payload: object, depth: int) -> str:
        """Detect identity reuse for a different position or score convention."""
        return hashlib.sha256(
            json.dumps(
                [depth, payload], sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()

    def get(self, observation: str, node: str, input_digest: str) -> float | None:
        """Read an authenticated prediction or report a cache miss."""
        row = self.connection.execute(
            "SELECT input,value,digest FROM predictions WHERE observation=? AND node=?",
            (observation, node),
        ).fetchone()
        if row is None:
            return None
        require(
            row[0] == input_digest
            and math.isfinite(row[1])
            and row[2] == self.result_digest(observation, node, input_digest, row[1]),
            "Cached prediction has a different position or invalid value.",
        )
        return float(row[1])

    def put(self, observation: str, node: str, input_digest: str, value: float) -> None:
        """Stage one finite prediction with its position and value identities."""
        require(math.isfinite(value), "Cannot cache a nonfinite prediction.")
        self.connection.execute(
            "INSERT INTO predictions(observation,node,input,value,digest) VALUES(?,?,?,?,?)",
            (
                observation,
                node,
                input_digest,
                value,
                self.result_digest(observation, node, input_digest, value),
            ),
        )

    @staticmethod
    def result_digest(
        observation: str, node: str, input_digest: str, value: float
    ) -> str:
        """Detect damaged cached operands before using them in a proposal."""
        return hashlib.sha256(
            json.dumps(
                [observation, node, input_digest, float(value)],
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()

    @contextmanager
    def batch(self) -> Iterator[PredictionCache]:
        """Persist computed values before their queue packet becomes visible."""
        try:
            with self.connection:
                yield self
        finally:
            self.connection.close()
