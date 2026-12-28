"""Bounded disk memoization of raw predictions, never of EMA/tree values."""

import hashlib
import json
import logging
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
        self.observation: str | None = None
        self.allow_recompute = False
        self.skipped_writes = 0
        try:
            self.connection.execute("PRAGMA synchronous=FULL")
            self.page_size = self._pages("page_size")
            self.max_pages = max_bytes // self.page_size
            require(
                self.max_pages >= 2 and self._pages("page_count") <= self.max_pages,
                "Prediction cache does not fit its configured byte limit.",
            )
            self.connection.execute(f"PRAGMA max_page_count={self.max_pages}")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "observation TEXT NOT NULL, node TEXT NOT NULL, input TEXT NOT NULL, "
                "value REAL NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(observation,node)) WITHOUT ROWID"
            )
            self.connection.commit()
        except BaseException:
            self.connection.close()
            raise

    def _pages(self, pragma: str) -> int:
        """Read connection-local storage accounting, never infer a historical cap."""
        return int(self.connection.execute(f"PRAGMA {pragma}").fetchone()[0])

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
        self._check_observation(observation)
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
        self._check_observation(observation)
        require(math.isfinite(value), "Cannot cache a nonfinite prediction.")
        digest = self.result_digest(observation, node, input_digest, value)
        payload_bytes = 64 + sum(
            len(item.encode()) for item in (observation, node, input_digest, digest)
        )
        # Leave conservative space for payload/overflow and B-tree splits. This
        # is admission headroom, not a promise about SQLite's allocator. Any
        # unexpected SQLITE_FULL, I/O or corruption error still propagates.
        reserve_pages = 4 * (self.max_pages.bit_length() + 1) + 2 * (
            (payload_bytes + self.page_size - 1) // self.page_size
        )
        available = (
            self.max_pages - self._pages("page_count") + self._pages("freelist_count")
        )
        if available < reserve_pages:
            require(
                self.allow_recompute,
                "Prediction cache capacity exhausted; uncached inference requires "
                "verified deterministic CPU execution.",
            )
            self.skipped_writes += 1
            return
        self.connection.execute(
            "INSERT INTO predictions(observation,node,input,value,digest) VALUES(?,?,?,?,?)",
            (
                observation,
                node,
                input_digest,
                value,
                digest,
            ),
        )

    def _check_observation(self, observation: str) -> None:
        require(
            self.observation is None or observation == self.observation,
            "Prediction cache batch inference identity changed.",
        )

    def _retire_obsolete(self, observation: str) -> None:
        """Reclaim indexed old identities with bounded transactions, no VACUUM.

        Caller holds the existing producer lease. Partial maintenance is safe:
        queued packets and accepted EMA evidence own their numerical operands.
        """
        for comparison in ("<", ">"):
            while True:
                with self.connection:
                    removed = self.connection.execute(
                        "DELETE FROM predictions WHERE (observation,node) IN "
                        "(SELECT observation,node FROM predictions WHERE observation "
                        f"{comparison} ? LIMIT 2048)",
                        (observation,),
                    ).rowcount
                if removed < 2048:
                    break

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
    def batch(
        self, *, observation: str | None = None, allow_recompute: bool = False
    ) -> Iterator[PredictionCache]:
        """Persist cached operands before publication; only verified callers evict."""
        try:
            require(
                not allow_recompute or bool(observation),
                "Cache recomputation requires an explicit inference identity.",
            )
            self.observation = observation
            self.allow_recompute = allow_recompute
            if allow_recompute:
                assert observation is not None
                self._retire_obsolete(observation)
            with self.connection:
                yield self
        finally:
            self.connection.close()
            if self.skipped_writes:
                logging.getLogger(__name__).info(
                    "Prediction cache configured capacity: %d writes skipped; "
                    "deterministic uncached inference, ceiling=%d bytes",
                    self.skipped_writes,
                    self.max_pages * self.page_size,
                )
