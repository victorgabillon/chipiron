#!/usr/bin/env bash
# Hosted desktop imports need Qt/OpenGL; the Streamlit dashboard lane does not.
set -euo pipefail

mkdir -p .ci-reports
trap 'status=$?; if (( status != 0 )); then
  echo "::error title=System dependency installation failed::Infrastructure setup failed before tests; inspect system-dependencies.log. No automatic retry."
fi; exit "$status"' EXIT

# The workflow bounds the whole step to five minutes, including package scripts.
# Bound individual network/lock waits too; failed indexes must not look successful.
apt_options=(
  -o Acquire::http::Timeout=30
  -o Acquire::https::Timeout=30
  -o Acquire::Retries=0
  -o DPkg::Lock::Timeout=60
)
{
  sudo apt-get "${apt_options[@]}" -o APT::Update::Error-Mode=any update
  sudo env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" install -y \
    libegl1 libgl1 libglu1-mesa-dev libxrender-dev libxi-dev \
    libxkbcommon-dev libxkbcommon-x11-dev libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-xinerama0 libx11-xcb-dev
} 2>&1 | tee .ci-reports/system-dependencies.log
