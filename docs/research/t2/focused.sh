#!/usr/bin/env bash
# Invoke with bash, never source this file into an interactive terminal.
# No shell options are changed in the caller; all detailed output is retained.

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    printf 'Run this script with bash; do not source it.\n' >&2
    return 2
fi

if [[ $# != 1 ]]; then
    printf 'Usage: bash %s /absolute/path/to/new-runtime\n' "$0" >&2
    exit 2
fi

t2_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
t2_runtime=$1

if [[ $t2_runtime != /* || -e $t2_runtime ]]; then
    printf 'Choose a new absolute runtime path; existing results are preserved: %s\n' "$t2_runtime" >&2
    exit 2
fi

if ! mkdir -p -- "$(dirname -- "$t2_runtime")"; then
    exit 2
fi
t2_console=$(mktemp "${t2_runtime}.console.XXXXXXXX.log") || exit 2
printf 'Detailed log: %s\n' "$t2_console"

for t2_phase in setup focused; do
    printf 'Running %s; output is being saved.\n' "$t2_phase"
    if python3 "$t2_script_dir/external.py" "$t2_phase" --runtime "$t2_runtime" >> "$t2_console" 2>&1; then
        printf '%s: completed successfully.\n' "$t2_phase"
    else
        t2_status=$?
        printf '%s\n' "$t2_status" > "${t2_console}.exit"
        printf '%s failed (exit %s).\nLog: %s\nEvidence: %s/%s-*/\n' \
            "$t2_phase" "$t2_status" "$t2_console" "$t2_runtime" "$t2_phase" >&2
        exit "$t2_status"
    fi
done

printf '0\n' > "${t2_console}.exit"
printf 'Focused validation completed. Review %s/focused-*/ before proceeding.\n' "$t2_runtime"
