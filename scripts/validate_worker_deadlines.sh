#!/usr/bin/env bash
# Owner-run validation; existing dependencies, disposable fixtures, no experiment.
set -eu

T2_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
T2_PYTHON=${1:?Pass the existing qualified Python executable}
T2_OUTPUT_ROOT=${2:?Pass an existing directory for validation evidence}
T2_SUITE=${3:-all}
if [[ "$T2_SUITE" != "all" && "$T2_SUITE" != "remaining" ]]; then
    printf 'Suite must be all or remaining.\n' >&2
    exit 2
fi
T2_EVIDENCE=$(mktemp -d "$T2_OUTPUT_ROOT/worker-deadline-check-XXXXXXXX")
printf 'Evidence: %s\n' "$T2_EVIDENCE"
export UV_OFFLINE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
export CHIPIRON_OUTPUT_DIR="$T2_EVIDENCE/test-output"
export PYTHONPATH="$T2_SOURCE"
export CHIPIRON_TEST_INSTALLED=1
cd "$T2_SOURCE"

cat > "$T2_EVIDENCE/identity.py" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

source = Path(sys.argv[1])
def git(*args):
    return subprocess.check_output(['git', *args], cwd=source)

untracked = git('ls-files', '--others', '--exclude-standard', '-z').split(b'\0')
print(json.dumps({
    'commit': git('rev-parse', 'HEAD').decode().strip(),
    'tree': git('rev-parse', 'HEAD^{tree}').decode().strip(),
    'diff_sha256': hashlib.sha256(git('diff', '--binary', 'HEAD')).hexdigest(),
    'status': git('status', '--porcelain=v1').decode(),
    'untracked_sha256': {
        name.decode(): hashlib.sha256((source / name.decode()).read_bytes()).hexdigest()
        for name in untracked if name
    },
}, indent=2, sort_keys=True))
PY
"$T2_PYTHON" -I -B "$T2_EVIDENCE/identity.py" "$T2_SOURCE" > "$T2_EVIDENCE/source-before.json"
git diff --binary HEAD > "$T2_EVIDENCE/source.diff"

# Native lifecycle children use -I and the installed package. The parent must
# use those same bytes; a checkout-only sys.path override is insufficient.
if "$T2_PYTHON" -I -B - "$T2_SOURCE" > "$T2_EVIDENCE/installed-identity.log" 2>&1 <<'PY'
import importlib.util
import sys
from pathlib import Path
import chipiron

source = Path(sys.argv[1])
assert Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), (
    'Use a matching installed candidate, not an editable checkout.'
)
spec = importlib.util.spec_from_file_location('external_identity', source / 'docs/research/t2/external.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.identity(source)
PY
then
    printf 'Verified matching installed source for parent and native child processes.\n'
else
    T2_EXIT=$?
    printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/validation.exit"
    printf 'Stopped before pytest: installed candidate differs or is unavailable. See %s/installed-identity.log.\n' "$T2_EVIDENCE"
    exit "$T2_EXIT"
fi

printf 'Running focused deadline and lifecycle checks; 15-minute ceiling, no downloads.\n'
if timeout --signal=INT --kill-after=5s 900 "$T2_PYTHON" -I -B - "$T2_SOURCE" "$T2_EVIDENCE" "$T2_SUITE" \
    > "$T2_EVIDENCE/pytest.log" 2>&1 <<'PY'
import importlib.metadata
import json
import sys
from pathlib import Path

source, evidence = map(Path, sys.argv[1:3])
suite = sys.argv[3]
sys.path.insert(0, str(source))
import chipiron
import pytest

assert Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
(evidence / 'environment.json').write_text(json.dumps({
    'python': sys.version,
    'executable': sys.executable,
    'chipiron_source': chipiron.__file__,
    'versions': {p: importlib.metadata.version(p) for p in (
        'torch', 'algorhino-anemone', 'atomheart', 'algorhino-coral',
        'valanga', 'parsley-coco', 'numpy', 'pandas', 'pytest',
    )},
}, indent=2) + '\n')
selected = [
    'tests/environments/test_morpion_job_clock_domains.py',
    'tests/environments/test_morpion_cluster_lifetime.py',
    'tests/environments/test_morpion_optional_worker_timeout.py',
    'tests/environments/test_morpion_growth_runtime_policy.py',
    'tests/environments/test_morpion_continuous_native_lifecycle.py',
    'tests/environments/test_morpion_dataset_publication_contention.py',
]
if suite == 'remaining':
    selected = selected[-2:]
args = [
    '-q', '-o', 'addopts=', '-p', 'no:cacheprovider', '--maxfail=1',
    '--basetemp=' + str(evidence / 'pytest-tmp'),
    '--junitxml=' + str(evidence / 'junit.xml'),
    *selected,
]
(evidence / 'pytest-args.json').write_text(json.dumps(args, indent=2) + '\n')
raise SystemExit(pytest.main(args))
PY
then
    T2_EXIT=0
else
    T2_EXIT=$?
fi
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/pytest.exit"
"$T2_PYTHON" -I -B "$T2_EVIDENCE/identity.py" "$T2_SOURCE" > "$T2_EVIDENCE/source-after.json"
if ! cmp -s "$T2_EVIDENCE/source-before.json" "$T2_EVIDENCE/source-after.json"; then
    printf 'Source changed during validation; review evidence.\n'
    T2_EXIT=2
fi
sha256sum "$T2_EVIDENCE/pytest.log" > "$T2_EVIDENCE/pytest.log.sha256"
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/validation.exit"
printf 'Validation exit %s. Return this evidence for review: %s\n' "$T2_EXIT" "$T2_EVIDENCE"
printf 'No scientific experiment was started.\n'
exit "$T2_EXIT"
