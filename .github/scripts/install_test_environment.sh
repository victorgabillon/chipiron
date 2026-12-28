#!/usr/bin/env bash
# Hosted-only installer override; ordinary local Tox keeps its pip contract.
set -euo pipefail

: "${PIP_CONSTRAINT:?The scientific preparation constraint must be set}"
if [[ ! -r "$PIP_CONSTRAINT" ]]; then
  echo "Cannot read scientific preparation constraint: $PIP_CONSTRAINT" >&2
  exit 1
fi

installer_backend="${CI_INSTALLER:-uv}"
installer_overrides=()
case "$installer_backend" in
  uv)
    uv_version="$(uv --version)"
    if [[ "$uv_version" != "uv 0.11.29" && "$uv_version" != "uv 0.11.29 "* ]]; then
      echo "Expected uv 0.11.29; found $uv_version" >&2
      exit 1
    fi
    # uv ignores PIP_* settings. Pass both runtime and build constraints explicitly;
    # preserve pip's combined-index resolution, eager bytecode, and independent files.
    # Native pyproject overrides require the tool.tox prefix. Quote substituted paths
    # inside the override so Tox preserves interpreter/constraint paths with spaces.
    installer_overrides=(
      -x 'tool.tox.env.py314.allowlist_externals=uv'
      -x 'tool.tox.env.py314.install_command=uv pip install --python "{env_python}" --constraint "{env:PIP_CONSTRAINT}" --build-constraint "{env:PIP_CONSTRAINT}" --default-index https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --compile-bytecode --link-mode copy --no-config --no-python-downloads {opts} {packages}'
    )
    ;;
  pip) ;;
  *)
    echo "Expected CI_INSTALLER=uv or pip; found $installer_backend" >&2
    exit 1
    ;;
esac

shopt -s nullglob
wheels=(.ci-dist/*.whl)
if (( ${#wheels[@]} != 1 )); then
  echo "Expected exactly one shared candidate wheel" >&2
  exit 1
fi

mkdir -p .ci-reports
python -m tox -e py314 "${installer_overrides[@]}" \
  --installpkg "${wheels[0]}" --notest \
  --result-json .ci-reports/install-tox.json

mkdir -p .tox/py314/tmp/dist
cp .ci-dist/* .tox/py314/tmp/dist/
