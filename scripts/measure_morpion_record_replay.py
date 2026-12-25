"""Owner-run, offline replay measurements; no scientific jobs or installations.

One fresh output directory, at most 600 seconds in total, 4 GiB retained allowance,
8 GiB free-space preflight. Run with the existing compatible interpreter and this
checkout on PYTHONPATH. Logs, source/dependency identities and exit code persist.
"""

import argparse
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def backend(work_dir: Path, *, verify: bool) -> dict[str, Any]:
    """Measure fresh/cached compact paths independently of Streamlit startup."""
    started = time.perf_counter()
    from chipiron.environments.morpion.bootstrap.dashboard.record_replay import (
        load_leaderboard_replay,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        load_dashboard_snapshot,
    )

    imported = time.perf_counter()
    snapshot = load_dashboard_snapshot(work_dir, record_only=True)
    observed = time.perf_counter()
    saved = load_leaderboard_replay(work_dir, snapshot.generation)
    loaded = time.perf_counter()
    cached = load_leaderboard_replay(work_dir, snapshot.generation)
    reopened = time.perf_counter()
    result: dict[str, Any] = {
        "backend_import_seconds": imported - started,
        "dashboard_metadata_seconds": observed - imported,
        "metadata_scope": "record_only",
        "compact_cold_seconds": loaded - observed,
        "compact_cached_seconds": reopened - loaded,
        "compact_tree_reads": 0,
        "source_verification": "not requested" if not verify else "pending",
        "compact_index_construction": "not used",
        "compact_selection": "first persisted 5T leaderboard entry; not snapshot ranking",
    }
    if saved is not None:
        assert cached is not None and cached.replay is saved.replay
        result.update(
            moves=saved.replay.moves_since_start,
            points=saved.replay.total_points,
            fingerprint=saved.replay.fingerprint,
            saved_generation=saved.generation,
            current_generation=snapshot.generation,
            sequence_reconstruction_seconds=saved.replay.reconstruction_seconds,
            svg_rendering_seconds=saved.replay.rendering_seconds,
        )
    print(json.dumps({"compact_completed": result}), flush=True)
    if verify:
        from unittest.mock import patch

        from chipiron.environments.morpion.bootstrap.dashboard.history_view import (
            build_current_certified_record_board_view,
        )
        from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
            ShardedTrainingGenerationView,
        )

        original = ShardedTrainingGenerationView._source_identity
        verification: list[float] = []

        def timed_identity(view: ShardedTrainingGenerationView) -> str:
            before = time.perf_counter()
            try:
                return original(view)
            finally:
                verification.append(time.perf_counter() - before)

        for label in ("authenticated_cold", "authenticated_index_reuse"):
            timings: dict[str, object] = {}
            verification.clear()
            # Time the original source-byte verifier without bypassing any work.
            # Canonical/contract validation stays in inclusive index timings.
            with patch.object(
                ShardedTrainingGenerationView, "_source_identity", timed_identity
            ):
                board = build_current_certified_record_board_view(
                    work_dir, timings=timings
                )
            timings["source_byte_verification_seconds"] = sum(verification)
            timings["source_byte_verification_calls"] = len(verification)
            result[label] = timings
            result["verified_moves"] = board.moves_since_start if board else None
        result["source_verification"] = (
            "Source-byte hashing/identity verification is timed around the unchanged verifier. "
            "Reader/index timings are inclusive and also contain canonical/contract checks; "
            "overlapping observations are not additive."
        )
    return result


def _stop(process: subprocess.Popen[Any]) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def _run(command: list[str], output: Path, deadline: float) -> None:
    output.with_suffix(".command.json").write_text(json.dumps(command, indent=2))
    with output.open("wb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=max(1, deadline - time.monotonic()))
            if code:
                message = f"Command failed ({code}); see {output}"
                raise RuntimeError(message)
        except subprocess.TimeoutExpired:
            output.with_suffix(".timeout.txt").write_text(
                "Inconclusive: command exceeded the remaining measurement cap.\n"
            )
            raise
        finally:
            _stop(process)
            output.with_suffix(".exit-code.txt").write_text(
                str(process.returncode) + "\n"
            )


def _ui(work_dir: Path, output: Path, attempt: int, deadline: float) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        "-B",
        "-m",
        "streamlit",
        "run",
        str(
            REPO
            / "src/chipiron/environments/morpion/bootstrap/dashboard_streamlit_entry.py"
        ),
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--theme.base=light",
        "--",
        "--work-dir",
        str(work_dir),
    ]
    started = time.perf_counter()
    with (output / f"server-{attempt}.log").open("wb") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            ready_limit = min(deadline, time.monotonic() + 30)
            url = f"http://127.0.0.1:{port}"
            while time.monotonic() < ready_limit:
                try:
                    with urllib.request.urlopen(
                        url + "/_stcore/health", timeout=1
                    ) as response:
                        if response.status == 200:
                            break
                except OSError:
                    if server.poll() is not None:
                        message = "Dashboard server exited; inspect server log."
                        raise RuntimeError(message) from None
                    time.sleep(0.1)
            else:
                message = "Dashboard startup exceeded 30 seconds."
                raise TimeoutError(message)
            (output / f"startup-{attempt}.json").write_text(
                json.dumps({"server_startup_seconds": time.perf_counter() - started})
            )
            _run(
                [
                    "node",
                    str(REPO / "scripts/measure_morpion_record_replay_ui.mjs"),
                    url,
                    str(output),
                    str(attempt),
                ],
                output / f"browser-{attempt}.log",
                min(deadline, time.monotonic() + 60),
            )
        finally:
            _stop(server)
            (output / f"server-{attempt}.exit-code.txt").write_text(
                str(server.returncode) + "\n"
            )


def main() -> None:
    """Retain completed evidence; never reuse an old output directory or install."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-source", action="store_true")
    parser.add_argument(
        "--seconds",
        type=int,
        default=600,
        help="Remaining authorized measurement seconds (1-600)",
    )
    parser.add_argument("--backend-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600:
        parser.error(
            "--seconds must be between 1 and 600; retries share the original allowance"
        )
    if args.backend_child:
        print(json.dumps(backend(args.work_dir, verify=args.verify_source), indent=2))
        return
    if args.output is None:
        parser.error("--output is required")
    output = args.output.resolve()
    if output.is_relative_to(args.work_dir.resolve()) or output.is_relative_to(REPO):
        parser.error("Output must be external to source and scientific artifacts")
    if shutil.disk_usage(output.parent).free < 8 * 1024**3:
        parser.error("8 GiB free-space preflight failed")
    if not shutil.which("node") or not (
        shutil.which("google-chrome") or shutil.which("chromium")
    ):
        parser.error("Existing Node and Chrome are required; nothing will be installed")
    output.mkdir(exist_ok=False)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPATH"] = (
        str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    os.environ["XDG_CACHE_HOME"] = str(output / "cache")
    os.environ["TMPDIR"] = str(output)
    deadline = time.monotonic() + args.seconds

    def git(*values: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(REPO), *values], text=True
        ).strip()

    identity = {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "status": git("status", "--porcelain"),
        "python": sys.executable,
        "work_dir": str(args.work_dir.resolve()),
        "cap_seconds": args.seconds,
        "retention_bytes": 4 * 1024**3,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("atomheart", "algorhino-anemone", "streamlit", "valanga")
        },
    }
    (output / "source.json").write_text(json.dumps(identity, indent=2))
    code = 1
    try:
        if identity["status"]:
            message = "Measurement requires the committed, clean review candidate."
            raise RuntimeError(message)
        for attempt in (1, 2):
            command = [
                sys.executable,
                "-B",
                str(Path(__file__)),
                "--work-dir",
                str(args.work_dir),
                "--backend-child",
            ]
            _run(command, output / f"backend-{attempt}.log", deadline)
            _ui(args.work_dir, output, attempt, deadline)
        # Preserve inexpensive user-visible measurements even if full historical
        # authentication subsequently exhausts the shared deadline.
        if args.verify_source:
            _run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__)),
                    "--work-dir",
                    str(args.work_dir),
                    "--backend-child",
                    "--verify-source",
                ],
                output / "verification.log",
                deadline,
            )
        if git("rev-parse", "HEAD") != identity["commit"] or git(
            "status", "--porcelain"
        ):
            message = "Source changed during measurement."
            raise RuntimeError(message)
        used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if used > identity["retention_bytes"]:
            message = "Measurement exceeded the retained-output allowance; preserve evidence and review."
            raise RuntimeError(message)
        code = 0
    finally:
        (output / "exit-code.txt").write_text(str(code) + "\n")
    print(
        f"Completed: {output} (exit {code}); compare backend and browser reports separately."
    )


if __name__ == "__main__":
    main()
