#!/usr/bin/env bash
# Owner-only read-only checkpoint review. No installation, test rerun or migration.
set -eu
T2_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
T2_PYTHON=${1:?Pass the original qualified Python executable}
T2_WORK=${2:?Pass the stopped scientific workspace}
T2_OUTPUT_ROOT=${3:?Pass the existing audit root}
T2_EVIDENCE=$(mktemp -d "$T2_OUTPUT_ROOT/queue-resume-review-XXXXXXXX")
mkdir "$T2_EVIDENCE/result" "$T2_EVIDENCE/scratch"
printf 'Evidence: %s\n' "$T2_EVIDENCE"
export UV_OFFLINE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$T2_EVIDENCE/scratch"
unset PYTHONPATH
git -C "$T2_SOURCE" rev-parse HEAD 'HEAD^{tree}' > "$T2_EVIDENCE/source-before.txt"
git -C "$T2_SOURCE" status --porcelain=v1 > "$T2_EVIDENCE/status-before.txt"
git -C "$T2_SOURCE" diff --binary HEAD > "$T2_EVIDENCE/source-before.diff"

printf 'Reading saved tree, nine learned parents and suspended jobs (15-minute ceiling).\n'
if timeout --signal=INT --kill-after=20s 900 "$T2_PYTHON" -I -B \
    "$T2_SOURCE/scripts/review_queued_reevaluation_resume.py" \
    --work-dir "$T2_WORK" --evidence "$T2_EVIDENCE/result" \
    > "$T2_EVIDENCE/review.log" 2>&1; then
    T2_EXIT=0
else
    T2_EXIT=$?
fi
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/review.exit"
git -C "$T2_SOURCE" rev-parse HEAD 'HEAD^{tree}' > "$T2_EVIDENCE/source-after.txt"
git -C "$T2_SOURCE" status --porcelain=v1 > "$T2_EVIDENCE/status-after.txt"
git -C "$T2_SOURCE" diff --binary HEAD > "$T2_EVIDENCE/source-after.diff"
for T2_KIND in source status; do
    if ! cmp -s "$T2_EVIDENCE/$T2_KIND-before.txt" "$T2_EVIDENCE/$T2_KIND-after.txt"; then
        T2_EXIT=2
    fi
done
if ! cmp -s "$T2_EVIDENCE/source-before.diff" "$T2_EVIDENCE/source-after.diff"; then
    T2_EXIT=2
fi
sha256sum "$T2_EVIDENCE/review.log" > "$T2_EVIDENCE/review.log.sha256"
printf '%s\n' "$T2_EXIT" > "$T2_EVIDENCE/validation.exit"
printf 'Review exit %s. Return: %s\n' "$T2_EXIT" "$T2_EVIDENCE"
printf 'No scientific run started; existing state and time allowance are preserved.\n'
exit "$T2_EXIT"
