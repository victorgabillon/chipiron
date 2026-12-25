#!/usr/bin/env bash
# Owner-run installed-wheel qualification only. No scientific launch or download.
set -euo pipefail
SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
RUNTIME=${1:?Pass a NEW absolute runtime directory}
python3 - <<'PY'
import os
from pathlib import Path
active = []
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit() or int(entry.name) == os.getpid():
        continue
    try:
        argv = (entry / 'cmdline').read_bytes().decode().split('\0')
    except (OSError, UnicodeError):
        continue
    if any(arg.startswith('chipiron.environments.morpion.bootstrap.') for arg in argv):
        active.append(int(entry.name))
assert not active, f'Native Morpion processes present {active}; preserve them and qualify after they finish'
PY
python3 "$SOURCE/docs/research/t2/external.py" setup --runtime "$RUNTIME"
python3 "$SOURCE/docs/research/t2/external.py" parity --runtime "$RUNTIME"
python3 "$SOURCE/docs/research/t2/external.py" focused --runtime "$RUNTIME"
python3 "$SOURCE/docs/research/t2/external.py" checks --runtime "$RUNTIME"
printf 'Focused qualification finished. Review receipts before FULL or scientific decisions.\n'
