#!/usr/bin/env bash
# Focused orchestration checks only; installed scientific FULL remains required.
set -euo pipefail
: "${CI_PYTHON:?Set CI_PYTHON to an existing Python 3.14.10 environment}"
: "${CI_REPORT_ROOT:?Set CI_REPORT_ROOT outside source and historical experiments}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "$CI_REPORT_ROOT"
report_dir=$(mktemp -d "$CI_REPORT_ROOT/focused.XXXXXX")
trap 'status=$?; printf "%s\n" "$status" > "$report_dir/exit-code.txt"; printf "Reports: %s (exit %s)\n" "$report_dir" "$status"' EXIT
git rev-parse HEAD > "$report_dir/commit.txt"
git rev-parse 'HEAD^{tree}' > "$report_dir/tree.txt"
git status --porcelain > "$report_dir/status.txt"
if test -s "$report_dir/status.txt"; then
  printf 'Commit the reviewed candidate before validation. See status.txt.\n' >&2
  exit 2
fi
export PATH="$(dirname "$CI_PYTHON"):$PATH"
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export QT_QPA_PLATFORM=offscreen

run_check() {
  local name=$1
  shift
  local status=0
  "$@" > "$report_dir/$name.log" 2>&1 || status=$?
  printf '%s\n' "$status" > "$report_dir/$name.exit-code.txt"
  return "$status"
}

# No setup/install step. Tox must match the project pin even for config parsing.
# Ruff 0.17.3 remains permitted for focused feedback; GitHub uses Ruff 0.17.6.
# These checks do not qualify the hosted toolchain.
run_check environment "$CI_PYTHON" - <<'PY'
import importlib.metadata as m
import importlib.util
import json
import os
import sys

from packaging.requirements import Requirement

print(sys.executable, sys.version)
print('PYTHONPATH:', os.environ.get('PYTHONPATH', ''))
print('Tox module:', importlib.util.find_spec('tox'))
print(json.dumps(sorted((d.metadata['Name'], d.version) for d in m.distributions()), indent=2))
assert sys.version_info[:3] == (3, 14, 10)
for name, versions in {
    'pytest': {'9.2.0'}, 'pytest-xdist': {'3.8.0'}, 'pytest-cov': {'7.1.0'},
    'coverage': {'7.17.0'}, 'PyYAML': {'6.0.3'}, 'ruff': {'0.17.3', '0.17.6'},
    'tox': {'4.67.16'},
}.items():
    actual = m.version(name)
    if actual not in versions:
        raise SystemExit(
            f'{name}: installed {actual}, required {sorted(versions)}. '
            'No installation attempted. See docs/ci_validation.md; '
            'do not upgrade the scientific environment.'
        )
for raw in m.requires('tox') or []:
    requirement = Requirement(raw)
    if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
        actual = m.version(requirement.name)
        if actual not in requirement.specifier:
            raise SystemExit(f'Tox requires {requirement}; installed {actual}. No installation attempted.')
PY

files=(.github/scripts/ci_evidence.py scripts/ci_test_metrics.py scripts/ci_validation.py scripts/ci_latency.py
  tests/maintenance/test_ci_test_metrics.py tests/maintenance/test_ci_validation.py)
run_check format "$CI_PYTHON" -m ruff format --check "${files[@]}"
run_check lint "$CI_PYTHON" -m ruff check "${files[@]}"
run_check pytest "$CI_PYTHON" -m pytest --no-cov -n 2 --dist=loadfile \
  --confcutdir=tests/maintenance \
  tests/maintenance/test_ci_test_metrics.py tests/maintenance/test_ci_validation.py \
  -k 'not parser_contract_restores_shared_capture_before_metrics_warning' \
  --basetemp="$report_dir/pytest-tmp" -o "cache_dir=$report_dir/pytest-cache" \
  --junitxml="$report_dir/pytest.xml"
# The excluded existing test launches application-level subprocesses; it stays
# in required installed-package FULL, which this dependency-only check cannot replace.
git rev-parse HEAD > "$report_dir/commit-after.txt"
git rev-parse 'HEAD^{tree}' > "$report_dir/tree-after.txt"
cmp "$report_dir/commit.txt" "$report_dir/commit-after.txt"
cmp "$report_dir/tree.txt" "$report_dir/tree-after.txt"
