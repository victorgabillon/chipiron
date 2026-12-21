#!/usr/bin/env bash
# Owner-run native queue checks. Existing Python only; no installation or live-run access.
set -eu

T2_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
T2_PYTHON=${1:?Pass the existing qualified Python executable}
T2_OUTPUT_ROOT=${2:?Pass an existing directory for validation evidence}
T2_TIMEOUT=${3:-900}
T2_SUITE=${4:-all}
if [[ "$T2_SUITE" != "all" && "$T2_SUITE" != "lifetime" && "$T2_SUITE" != "probe" ]]; then
  printf 'Suite must be all, lifetime or probe.\n' >&2
  exit 2
fi
if [[ ! "$T2_TIMEOUT" =~ ^[0-9]+$ ]] || (( T2_TIMEOUT < 1 || T2_TIMEOUT > 900 )); then
  printf 'Validation ceiling must be between 1 and 900 seconds.\n' >&2
  exit 2
fi
T2_EVIDENCE=$(mktemp -d "$T2_OUTPUT_ROOT/reevaluation-queue-check-XXXXXXXX")
printf 'Evidence: %s\n' "$T2_EVIDENCE"

export UV_OFFLINE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
export CHIPIRON_OUTPUT_DIR="$T2_EVIDENCE/test-output"
export PYTHONPATH="$T2_SOURCE/src:$T2_SOURCE"
unset CHIPIRON_TEST_INSTALLED
cd "$T2_SOURCE"
git rev-parse HEAD 'HEAD^{tree}' > "$T2_EVIDENCE/source-before.txt"
git diff --binary HEAD > "$T2_EVIDENCE/source-before.diff"
git status --porcelain=v1 > "$T2_EVIDENCE/status-before.txt"

printf 'Running focused checks (%ss ceiling); detailed output is saved.\n' "$T2_TIMEOUT"
if timeout --signal=INT --kill-after=5s "$T2_TIMEOUT" "$T2_PYTHON" -I -B - "$T2_SOURCE" "$T2_EVIDENCE" "$T2_SUITE" \
    > "$T2_EVIDENCE/pytest.log" 2>&1 <<'PY'
import importlib.metadata
import json
import sys
from pathlib import Path

source, evidence = map(Path, sys.argv[1:3])
suite = sys.argv[3]
sys.path[:0] = [str(source / "src"), str(source)]
import chipiron
import pytest

assert Path(chipiron.__file__).resolve().is_relative_to(source / "src")
identity = {
    "python": sys.version,
    "executable": sys.executable,
    "chipiron_source": chipiron.__file__,
    "versions": {
        name: importlib.metadata.version(name)
        for name in ("torch", "algorhino-anemone", "pytest")
    },
}
(evidence / "environment.json").write_text(json.dumps(identity, indent=2) + "\n")
selected = [
    "tests/environments/test_morpion_persistent_workers.py",
    "tests/environments/test_morpion_cluster_lifetime.py",
]
if suite == "probe":
    selected = ["tests/environments/test_morpion_reevaluation_probe.py"]
if suite == "all":
    selected += [
        "tests/environments/test_morpion_reevaluation_probe.py",
        "tests/environments/test_morpion_reevaluation_queue.py",
        "tests/environments/test_morpion_reevaluation_reuse.py",
        "tests/environments/test_morpion_numeric_policy.py",
        "tests/environments/test_morpion_rolling_reevaluation.py::test_abc_progress_and_new_nodes_wait_for_next_finite_pass",
        "tests/environments/test_morpion_rolling_reevaluation.py::test_obsolete_inference_discards_only_batch_and_stale_packet_refuses",
        "tests/environments/test_morpion_tracked_ema.py::test_same_model_on_next_pass_does_not_accumulate",
        "tests/environments/test_morpion_tracked_ema.py::test_repacked_weights_repeat_after_cold_restore",
        "tests/environments/test_morpion_reevaluation_publication.py",
    ]
args = [
    "-q", "-o", "addopts=", "-p", "no:cacheprovider",
    "--basetemp=" + str(evidence / "pytest-tmp"),
    "--junitxml=" + str(evidence / "junit.xml"),
    "--maxfail=1",
    *selected,
]
(evidence / "pytest-args.json").write_text(json.dumps(args, indent=2) + "\n")
raise SystemExit(pytest.main(args))
PY
then
    T2_EXIT=0
else
    T2_EXIT=$?
fi
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/pytest.exit"
git rev-parse HEAD 'HEAD^{tree}' > "$T2_EVIDENCE/source-after.txt"
git diff --binary HEAD > "$T2_EVIDENCE/source-after.diff"
git status --porcelain=v1 > "$T2_EVIDENCE/status-after.txt"
if ! cmp -s "$T2_EVIDENCE/source-before.txt" "$T2_EVIDENCE/source-after.txt" ||
   ! cmp -s "$T2_EVIDENCE/source-before.diff" "$T2_EVIDENCE/source-after.diff" ||
   ! cmp -s "$T2_EVIDENCE/status-before.txt" "$T2_EVIDENCE/status-after.txt"; then
    printf 'Source changed during validation; review evidence.\n'
    T2_EXIT=2
fi
sha256sum "$T2_EVIDENCE/pytest.log" > "$T2_EVIDENCE/pytest.log.sha256"
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/validation.exit"
printf 'Validation exit %s. Review: %s\n' "$T2_EXIT" "$T2_EVIDENCE"
exit "$T2_EXIT"
