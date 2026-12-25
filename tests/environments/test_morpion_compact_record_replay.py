"""Compact previews must never imply snapshot identity, membership or ranking."""

import json
from pathlib import Path
from typing import Any

import pytest
from atomheart.games.morpion import MorpionDynamics, initial_state
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

from chipiron.environments.morpion.bootstrap.dashboard import record_replay as replay
from chipiron.environments.morpion.bootstrap.record_status import (
    fingerprint_morpion_state_payload,
)


@pytest.fixture(scope="module")
def terminal_payload() -> object:
    """Produce a tiny deterministic legal terminal fixture, unrelated to science."""
    state, dynamics = initial_state(), MorpionDynamics()
    for _ in range(150):
        actions = dynamics.all_legal_actions(state)
        if not actions:
            return MorpionStateCheckpointCodec().dump_state_ref(state)
        state = dynamics.step(state, actions[0]).next_state
    pytest.fail("Fixture did not terminate within its bound")


def entry(work_dir: Path, payload: object) -> dict[str, Any]:
    """Use the real producer's fingerprint contract, not the consumer helper."""
    state = MorpionStateCheckpointCodec().load_state_ref(payload)
    return {
        "variant": "5T",
        "run_work_dir": str(work_dir),
        "generation": 3,
        "cycle_index": 2,
        "is_exact": True,
        "is_terminal": True,
        "source": "certified_terminal_leaf",
        "timestamp_utc": "2026-12-24T12:00:00Z",
        "moves_since_start": state.moves,
        "total_points": len(state.points),
        "state_ref_payload": payload,
        "state_fingerprint": fingerprint_morpion_state_payload(
            variant="5T", state_ref_payload=payload
        ),
    }


def test_legal_reconstruction_once_and_browser_tags(
    terminal_payload: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One delta per move; every frame is encoded without prefix rereconstruction."""
    replay.prepare_replay.cache_clear()
    codec = MorpionStateCheckpointCodec
    original = codec.load_child_from_delta
    calls = []

    def delta(self: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["delta_ref"])
        return original(self, **kwargs)

    monkeypatch.setattr(codec, "load_child_from_delta", delta)
    payload_json = json.dumps(terminal_payload)
    prepared = replay.prepare_replay(payload_json)
    expected = codec().load_state_ref(terminal_payload)
    assert len(calls) == expected.moves
    assert prepared.total_points == len(expected.points) == 36 + expected.moves
    assert prepared.terminal
    assert prepared.svg.count('data-move="0"') == 36
    for move in range(1, expected.moves + 1):
        # Four segments, new point, numbered overlay circle and label.
        assert prepared.svg.count(f'data-move="{move}"') == 7
    assert replay.prepare_replay(payload_json) is prepared
    assert len(calls) == expected.moves
    assert prepared.fingerprint == fingerprint_morpion_state_payload(
        variant="5T", state_ref_payload=terminal_payload
    )


def test_saved_order_and_historical_provenance(
    tmp_path: Path, terminal_payload: object
) -> None:
    """Earlier provenance remains visible even when the current generation grows."""
    first = entry(tmp_path, terminal_payload)
    second = {**first, "generation": 4, "timestamp_utc": "2026-12-25T00:00:00Z"}
    path = tmp_path / "leaderboard.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    saved = replay.load_leaderboard_replay(tmp_path, 4)
    assert saved is not None and saved.generation == 3 and saved.cycle_index == 2
    assert saved.source == "leaderboard.jsonl"
    assert not hasattr(saved, "certified")
    # The first complete entry remains usable during a non-atomic trailing write.
    path.write_text(json.dumps(first) + '\n{"partial":')
    assert replay.load_leaderboard_replay(tmp_path, 5) == saved
    with pytest.raises(ValueError, match="future generation"):
        replay.load_leaderboard_replay(tmp_path, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"state_fingerprint": "sha256:incorrect"},
        {"moves_since_start": 1},
        {"total_points": 38},
        {"is_terminal": "true"},
        {"is_exact": False},
        {"generation": True},
        {"run_work_dir": "/different-run"},
        {"source": "frontier"},
        {"timestamp_utc": None},
        {"state_ref_payload": [0, [0]]},
    ],
)
def test_invalid_leaderboard_rejected(
    tmp_path: Path, terminal_payload: object, change: dict[str, object]
) -> None:
    """Corrupt top entries cannot silently promote a different lower-ranked game."""
    value = entry(tmp_path, terminal_payload)
    (tmp_path / "leaderboard.jsonl").write_text(
        json.dumps({**value, **change}) + "\n" + json.dumps(value)
    )
    with pytest.raises((ValueError, KeyError, TypeError)):
        replay.load_leaderboard_replay(tmp_path, 3)


def test_missing_incomplete_and_nonterminal_entries(tmp_path: Path) -> None:
    """An absent or damaged witness leaves the authenticated fallback available."""
    assert replay.load_leaderboard_replay(tmp_path, 3) is None
    path = tmp_path / "leaderboard.jsonl"
    for raw in (
        '{"variant":',
        '{"variant":"5T"}',
        "[]",
        "x" * (replay.MAX_WITNESS_BYTES + 1),
    ):
        path.write_text(raw)
        with pytest.raises((ValueError, KeyError, TypeError)):
            replay.load_leaderboard_replay(tmp_path, 3)
    value = entry(
        tmp_path, MorpionStateCheckpointCodec().dump_state_ref(initial_state())
    )
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="terminal claim"):
        replay.load_leaderboard_replay(tmp_path, 3)


@pytest.mark.parametrize("value", [True, False, 3.0, "3", None, -1.0])
def test_integer_metadata_rejects_nonintegers(
    tmp_path: Path,
    terminal_payload: object,
    monkeypatch: pytest.MonkeyPatch,
    value: object,
) -> None:
    """Strict integers apply to saved entries, current authority and restart caches."""
    import hashlib

    record = entry(tmp_path, terminal_payload)
    path = tmp_path / "leaderboard.jsonl"
    for field in ("generation", "cycle_index", "moves_since_start", "total_points"):
        path.write_text(json.dumps({**record, field: value}))
        with pytest.raises(ValueError, match=f"Invalid {field}"):
            replay.load_leaderboard_replay(tmp_path, 3)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Current run generation"):
        replay.load_leaderboard_replay(tmp_path, value)
    saved = replay.load_leaderboard_replay(tmp_path, 3)
    assert saved is not None
    monkeypatch.setenv(
        "XDG_CACHE_HOME", str(tmp_path.parent / f"cache-{tmp_path.name}")
    )
    replay.save_replay_preview(tmp_path, "identity", saved)
    cache = replay._cache_path(tmp_path)
    original = json.loads(cache.read_text())
    for field in ("generation", "cycle_index"):
        envelope = {**original, "body": {**original["body"], field: value}}
        envelope["sha256"] = hashlib.sha256(
            json.dumps(envelope["body"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cache.write_text(json.dumps(envelope))
        restored = replay.load_replay_preview(tmp_path, "identity")
        if value is None:
            assert restored is not None  # Unknown cache provenance remains supported.
        else:
            assert restored is None


def test_equal_scores_are_different_sequences() -> None:
    """Equal legal scores never collapse distinct replay identities or geometry."""
    state, dynamics = initial_state(), MorpionDynamics()
    codec = MorpionStateCheckpointCodec()
    boards = [
        dynamics.step(state, action).next_state
        for action in dynamics.all_legal_actions(state)[:2]
    ]
    prepared = [
        replay.prepare_replay(json.dumps(codec.dump_state_ref(board)))
        for board in boards
    ]
    assert prepared[0].total_points == prepared[1].total_points == 37
    assert prepared[0].fingerprint != prepared[1].fingerprint
    assert prepared[0].svg != prepared[1].svg
    assert not prepared[0].terminal and not prepared[1].terminal


def test_external_cache_restart_stale_and_corrupt(
    tmp_path: Path, terminal_payload: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent witnesses remain previews and bind run, generation and manifest."""
    run = tmp_path / "run"
    run.mkdir()
    manifest = run / "generation.json"
    manifest.write_text('{"generation":3,"record_shard":{"sha256":"aaa"}}')
    authority = {"generation": 3, "latest_tree_snapshot_path": "generation.json"}
    identity = replay.source_identity(run, authority, {})
    assert identity is not None
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (run / "leaderboard.jsonl").write_text(json.dumps(entry(run, terminal_payload)))
    saved = replay.load_leaderboard_replay(run, 3)
    assert saved is not None
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    replay.save_replay_preview(run, identity, saved)
    replay.prepare_replay.cache_clear()  # A fresh dashboard process has no memory cache.
    restored = replay.load_replay_preview(run, identity)
    assert restored is not None and restored.source == "external replay cache"
    assert restored.replay.svg == saved.replay.svg
    assert not hasattr(restored, "certified")
    assert replay.load_replay_preview(run, "changed") is None
    assert replay.source_identity(run, {**authority, "generation": 4}, {}) != identity
    manifest.write_text('{"generation":3,"record_shard":{"sha256":"bbb"}}')
    assert (
        replay.load_replay_preview(run, replay.source_identity(run, authority, {}))
        is None
    )
    manifest.write_bytes(before[manifest.name])
    cache = replay._cache_path(run)
    envelope = json.loads(cache.read_text())
    envelope["body"]["payload"] = [0, []]
    cache.write_text(json.dumps(envelope))
    assert replay.load_replay_preview(run, identity) is None
    cache.write_text('{"partial":')
    assert replay.load_replay_preview(run, identity) is None
    monkeypatch.setenv("XDG_CACHE_HOME", str(run / "cache"))
    with pytest.raises(ValueError, match="outside"):
        replay.save_replay_preview(run, identity, saved)
    assert before == {p.name: p.read_bytes() for p in run.iterdir()}


def test_compact_page_does_not_import_or_read_tree(
    tmp_path: Path, terminal_payload: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Record routing opens compact data without invoking fallback/history."""
    from streamlit.testing.v1 import AppTest

    from chipiron.environments.morpion.bootstrap.dashboard import history_view

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Compact replay must not touch the scientific tree")

    monkeypatch.setattr(
        history_view, "build_current_certified_record_board_view", forbidden
    )
    from chipiron.environments.morpion.bootstrap.dashboard.pages import record

    trends = []
    monkeypatch.setattr(record, "trend", lambda *args, **kwargs: trends.append(True))
    (tmp_path / "leaderboard.jsonl").write_text(
        json.dumps(entry(tmp_path, terminal_payload))
    )
    (tmp_path / "run_state.json").write_text('{"generation":4}')
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.app import run_dashboard_app\n"
        f"run_dashboard_app(Path({str(tmp_path)!r}))\n"
    ).run()
    app.radio(key="bootstrap_operator_page").set_value("Record").run()
    assert not app.exception
    assert any("Saved replay preview" in message.value for message in app.info)
    metrics = {m.label: m.value for m in app.metric}
    assert "Certified · total points" not in metrics
    assert metrics["Replay · total points"] == str(
        entry(tmp_path, terminal_payload)["total_points"]
    )
    component = app.get("component_instance")[0]
    args = json.loads(component.proto.json_args)
    assert args["total"] == entry(tmp_path, terminal_payload)["moves_since_start"]
    app.run()
    assert not app.exception
    assert (
        json.loads(app.get("component_instance")[0].proto.json_args)["identity"]
        == args["identity"]
    )
    assert not app.checkbox(key="record_show_history").value and not trends
    app.checkbox(key="record_show_history").check().run()
    assert not app.exception and trends == [True]


def test_fresh_compact_imports_are_lightweight(tmp_path: Path) -> None:
    """A fresh process must not import scientific tree/model modules for replay."""
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys\n"
                "from chipiron.environments.morpion.bootstrap.dashboard.record_replay import prepare_replay\n"
                "assert prepare_replay('[0, []]').total_points == 36\n"
                "assert not any(k == 'torch' or k.startswith('anemone') for k in sys.modules)\n"
                "from chipiron.environments.morpion.bootstrap.dashboard.pages import record\n"
                "from pathlib import Path\n"
                "from chipiron.environments.morpion.bootstrap.dashboard.view_model import load_dashboard_snapshot\n"
                "assert load_dashboard_snapshot(Path.cwd(), record_only=True).status == 'saved'\n"
                "assert not any(k == 'torch' or k.startswith('anemone') for k in sys.modules)\n"
            ),
        ],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_browser_navigation(tmp_path: Path) -> None:
    """Exercise the actual local component in Chrome, including zero backend calls."""
    import shutil
    import subprocess

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        pytest.skip("No existing local Chrome; never download a browser for this check")
    state, dynamics = initial_state(), MorpionDynamics()
    for _ in range(3):
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    prepared = replay.prepare_replay(
        json.dumps(MorpionStateCheckpointCodec().dump_state_ref(state))
    )
    args = {
        "svg": prepared.svg,
        "identity": "run:first",
        "variant": "5T",
        "total": 3,
        "terminal": False,
    }
    frontend = Path(replay.__file__).with_name("record_replay_frontend") / "index.html"
    script = r"""
<script>
const assert = (condition, message) => { if (!condition) throw new Error(message); };
const e = id => document.getElementById(id);
const messages = [];
window.postMessage = message => messages.push(message);
let tick;
window.setInterval = fn => { tick = fn; return 42; };
window.clearInterval = () => { tick = null; };
const args = ARGS;
const render = value => window.dispatchEvent(new MessageEvent('message', {source: window, data: {type: 'streamlit:render', args: value}}));
const check = (move, total = 3) => {
  assert(e('counter').textContent === `Move ${move} / ${total}`, 'move counter');
  assert(e('previous').disabled === (move === 0), 'previous bound');
  assert(e('next').disabled === (move === total), 'next bound');
  if (total) {
    assert(e('board').querySelectorAll('circle:not([hidden])').length === 36 + 2 * move, 'visible points');
    assert(e('board').querySelectorAll('line:not([hidden])').length === 4 * move, 'visible lines');
    assert(e('board').querySelectorAll('line.current').length === (move ? 4 : 0), 'highlight line');
  }
};
try {
  render(args); check(3);
  assert(e('first').textContent === 'Beginning' && e('last').textContent === 'End', 'clear endpoint buttons');
  e('previous').click(); check(2);
  e('previous').click(); check(1);
  e('first').click(); check(0);
  e('next').click(); check(1);
  e('jump').value = 2; e('jump').dispatchEvent(new Event('input')); check(2);
  render(args); check(2); // Unrelated Streamlit refresh preserves the local cursor.
  e('replay').dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true})); check(1);
  e('replay').dispatchEvent(new KeyboardEvent('keydown', {key: 'End', bubbles: true})); check(3);
  e('play').click(); check(0); assert(tick, 'play from end restarts');
  tick(); check(1);
  e('speed').value = 8; e('speed').dispatchEvent(new Event('change')); assert(tick, 'speed preserves playing');
  tick(); check(2); tick(); check(3); assert(tick === null, 'stop at end');
  e('play').click(); tick(); e('play').click(); check(1); assert(tick === null, 'pause');
  render({...args, identity: 'another-run'}); check(3);
  render({...args, identity: 'another-record'}); check(3);
  render({...args, identity: 'zero', total: 0}); check(0, 0);
  assert(e('play').disabled && e('first').disabled && e('last').disabled, 'zero bounds');
  assert(!messages.some(m => m.type === 'streamlit:setComponentValue'), 'navigation emitted a server event');
  document.body.setAttribute('data-test-result', 'PASS');
} catch (error) {
  document.body.setAttribute('data-test-result', 'FAIL: ' + error.message);
}
</script>
""".replace("ARGS", json.dumps(args).replace("<", "\\u003c"))
    page = tmp_path / "component.html"
    page.write_text(frontend.read_text().replace("</body>", script + "</body>"))
    result = subprocess.run(
        [
            chrome,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-background-networking",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp_path / 'chrome'}",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    assert 'data-test-result="PASS"' in result.stdout, result.stdout[-3000:]


def test_verification_is_invalidated_by_changed_authority(
    tmp_path: Path, terminal_payload: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session's verified label cannot survive a new generation or source race."""
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    from chipiron.environments.morpion.bootstrap.dashboard import history_view

    manifest = tmp_path / "generation.json"
    manifest.write_text('{"generation":3}')
    authority = {"generation": 3, "latest_tree_snapshot_path": "generation.json"}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(authority))
    (tmp_path / "leaderboard.jsonl").write_text(
        json.dumps(entry(tmp_path, terminal_payload))
    )
    monkeypatch.setattr(
        history_view,
        "build_current_certified_record_board_view",
        lambda *_: SimpleNamespace(state_ref_payload=terminal_payload),
    )
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.app import run_dashboard_app\n"
        f"run_dashboard_app(Path({str(tmp_path)!r}))\n"
    ).run()
    app.radio(key="bootstrap_operator_page").set_value("Record").run()
    app.button(key="record_verify_source").click().run()
    assert not app.exception and app.success
    app.run()
    assert not app.exception and app.success
    state_path.write_text(json.dumps({**authority, "generation": 4}))
    app.run()
    assert not app.exception and not app.success
    assert any("Saved replay preview" in message.value for message in app.info)
    assert "bootstrap_verified_replay" not in app.session_state
    with pytest.raises(ValueError, match="changed during verification"):
        replay.require_unchanged_source("old", "new")


def test_replay_component_resource_is_packaged() -> None:
    """Installed CI must load the HTML resource from its wheel with the pinned UI."""
    import importlib.metadata
    import importlib.resources
    import os
    import tomllib

    from streamlit.testing.v1 import AppTest

    resource = importlib.resources.files(
        "chipiron.environments.morpion.bootstrap.dashboard"
    ).joinpath("record_replay_frontend/index.html")
    html = resource.read_text()
    assert 'id="first"' in html and ">Beginning</button>" in html
    assert 'id="last"' in html and ">End</button>" in html
    assert "<script src=" not in html and "streamlit:setComponentValue" not in html
    if os.environ.get("CHIPIRON_TEST_INSTALLED") == "1":
        import streamlit

        project = tomllib.loads(
            (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
        )
        version = importlib.metadata.version("streamlit")
        assert project["project"]["optional-dependencies"]["dashboard"] == [
            f"streamlit=={version}"
        ]
        assert streamlit.__version__ == version
    app = AppTest.from_string(
        "from chipiron.environments.morpion.bootstrap.dashboard.record_replay import prepare_replay, render_prepared_replay\n"
        "render_prepared_replay(prepare_replay('[0, []]'), 'resource-test')\n"
    ).run()
    assert not app.exception
    args = json.loads(app.get("component_instance")[0].proto.json_args)
    assert args["total"] == 0 and args["svg"].count('data-move="0"') == 36
