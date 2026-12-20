#!/usr/bin/env bash
# Owner-run focused checks. Reuses the qualified Python; no installation or jobs.
set -eu

T2_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
T2_PYTHON=${1:?Pass the existing qualified Python executable}
T2_OUTPUT_ROOT=${2:?Pass an existing directory for validation evidence}
T2_EVIDENCE=$(mktemp -d "$T2_OUTPUT_ROOT/worker-timeout-check-XXXXXXXX")
printf 'Evidence: %s\n' "$T2_EVIDENCE"

export UV_OFFLINE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
export CHIPIRON_OUTPUT_DIR="$T2_EVIDENCE/test-output"
unset CHIPIRON_TEST_INSTALLED
cd "$T2_SOURCE"
git rev-parse HEAD 'HEAD^{tree}' > "$T2_EVIDENCE/source-before.txt"
git diff --binary HEAD > "$T2_EVIDENCE/source-before.diff"
git status --porcelain=v1 > "$T2_EVIDENCE/status-before.txt"

printf 'Running focused checks; detailed output is saved.\n'
if "$T2_PYTHON" -I -B - "$T2_SOURCE" "$T2_EVIDENCE" \
    > "$T2_EVIDENCE/pytest.log" 2>&1 <<'PY'
import importlib.metadata
import json
import sys
from pathlib import Path

source, evidence = map(Path, sys.argv[1:])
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
args = [
    "-q", "-o", "addopts=", "-p", "no:cacheprovider",
    "--basetemp=" + str(evidence / "pytest-tmp"),
    "--junitxml=" + str(evidence / "junit.xml"),
    "tests/environments/test_morpion_optional_worker_timeout.py",
    "tests/environments/test_morpion_worker_timeout_recovery.py",
    "tests/environments/test_morpion_growth_runtime_policy.py",
    "tests/environments/test_morpion_monitor_accounting.py",
    "tests/environments/test_morpion_candidate_execution.py::test_opt_in_and_cpu_reserve",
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
