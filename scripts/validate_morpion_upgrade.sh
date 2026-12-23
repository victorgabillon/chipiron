#!/usr/bin/env bash
# One reusable offline installed-candidate gate. The owner executes this script.
set -Eeuo pipefail
if (( $# != 5 )); then
  echo "Usage: $0 OUTPUT DEPENDENCY_PYTHON BASELINE_060_PYTHON BUILD_PYTHON STATIC_ENV" >&2
  exit 2
fi
out=$(realpath -m -- "$1")
dependency_python=$(realpath -s -- "$2")
baseline_python=$(realpath -s -- "$3")
build_python=$(realpath -s -- "$4")
static_env=$(realpath -s -- "$5")
repo=$(git -C "$(dirname -- "$0")/.." rev-parse --show-toplevel)
if [[ -e "$out" ]]; then
  printf 'Output already exists: %s. Preserve it and choose a fresh directory.\n' "$out" >&2
  exit 2
fi
if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
  printf 'Checkout has uncommitted changes: %s. Preserve them; validation requires a clean commit.\n' "$repo" >&2
  git -C "$repo" status --short >&2
  exit 2
fi
# 8 GiB for this gate, 32 GiB for the existing FULL, and a 20 GiB free floor.
"$dependency_python" -I -B -c 'import shutil,sys; assert shutil.disk_usage(sys.argv[1]).free >= 60*1024**3, "Need 60 GiB free (including concurrent FULL reservation)"' "$(dirname -- "$out")"
mkdir -- "$out"
exec 3>&1
printf 'Evidence: %s\n' "$out"
exec >"$out/validation.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" >"$out/exit-code.txt"; du -sb "$out" >"$out/retained-bytes.txt"; printf "Validation exit code: %s; evidence: %s\n" "$status" "$out" >&3' EXIT
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CHIPIRON_TEST_INSTALLED=1 MORPION_UPGRADE_BASELINE_PYTHON="$baseline_python"
export CHIPIRON_OUTPUT_DIR="$out/outputs"
mkdir "$out/source" "$out/dist" "$out/outputs" "$out/tmp"
export TMPDIR="$out/tmp"
git -C "$repo" rev-parse HEAD 'HEAD^{tree}' >"$out/SOURCE.txt"
printf 'Dependencies: %s\nHistorical producer: %s\nBuild tools: %s\nStatic tools: %s\n' "$dependency_python" "$baseline_python" "$build_python" "$static_env" >"$out/ENVIRONMENTS.txt"
git -C "$repo" archive HEAD | tar -xf - -C "$out/source"
"$baseline_python" -I -B -c 'from importlib.metadata import version; assert version("algorhino-anemone") == "0.6.0"; print("Baseline Anemone",version("algorhino-anemone"))'
"$dependency_python" -I -B -c 'from importlib.metadata import version; assert version("algorhino-anemone") == "0.7.0"; print("Target Anemone",version("algorhino-anemone"))'
"$dependency_python" -I -B -m venv --without-pip "$out/env"
candidate_python="$out/env/bin/python"
candidate_site=$("$candidate_python" -I -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
dependency_site=$("$dependency_python" -I -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$dependency_site" >"$candidate_site/retained_dependencies.pth"
"$build_python" -I -B -m build --no-isolation --wheel --outdir "$out/dist" "$out/source"
"$candidate_python" -I -B -m pip install --no-index --no-deps --ignore-installed --no-compile --target "$candidate_site" "$out"/dist/*.whl
"$candidate_python" -I -B -m pip check
sha256sum "$out"/dist/*.whl >"$out/wheel.sha256"
"$candidate_python" -I -B -m pip list --format=json >"$out/packages.json"
export PYTHONPATH="$out/source"
cd "$out/source"
static_site=$("$static_env/bin/python" -I -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# Collect independent static failures together before admitting scientific tests.
static_status=0
static_check() {
  local name="$1" code=0
  shift
  "$@" >"$out/$name.log" 2>&1 || code=$?
  printf '%s\n' "$code" >"$out/$name.exit"
  printf '%s exit code: %s\n' "$name" "$code"
  if (( code != 0 )); then static_status=1; fi
}
static_check format "$static_env/bin/ruff" format --check .
static_check ruff "$static_env/bin/ruff" check .
static_check mypy "$static_env/bin/mypy" --strict --python-executable "$candidate_python" src
static_check pyright /usr/bin/node "$static_site/pyright/dist/index.js" --pythonpath "$candidate_python" src
static_check pylint "$candidate_python" -I -B -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from pylint import run_pylint; run_pylint()' "$static_site" src
if (( static_status != 0 )); then exit 1; fi
"$candidate_python" -B -m pytest -o addopts= -ra \
  --basetemp "$out/pytest-tmp" --junitxml "$out/junit.xml" \
  tests/environments/test_morpion_code_upgrade.py \
  tests/environments/test_morpion_managed_sessions.py \
  tests/environments/test_morpion_prediction_origin_writes.py \
  tests/environments/test_morpion_tracked_ema.py \
  tests/environments/test_morpion_growth_admission_contention.py \
  tests/environments/test_morpion_growth_publication_overlap.py::test_worker_publishes_while_growth_is_inside_real_search \
  tests/environments/test_morpion_fork.py::test_complete_independent_fork \
  tests/environments/test_morpion_fork.py::test_live_size_tolerates_owned_directory_rename \
  tests/environments/test_morpion_fork.py::test_live_size_keeps_nontransient_failures
