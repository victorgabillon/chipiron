#!/usr/bin/env bash

# Phase 8.9 production-style launcher for the autonomous one-shot artifact
# pipeline workers using GNOME Terminal. One command opens four terminals for
# growth, dataset, training, and reevaluation under crash-only supervision
# loops.
#
# Usage:
#   chmod +x scripts/launch_morpion_gnome_cluster.sh
#   ./scripts/launch_morpion_gnome_cluster.sh

set -u

# Optional foreground hosting for the same four worker loops. The supervisor
# stops whole process groups, so a terminal server cannot escape the time cap.
MORPION_CLUSTER_HEADLESS="${MORPION_CLUSTER_HEADLESS:-0}"
MORPION_CLUSTER_MAX_SECONDS="${MORPION_CLUSTER_MAX_SECONDS:-42900}"
MORPION_CLUSTER_STOP_GRACE_SECONDS="${MORPION_CLUSTER_STOP_GRACE_SECONDS:-60}"
CLUSTER_PIDS=()
PERSISTENT_PIDS=()
CLUSTER_CACHE_ROOT=""
MORPION_SCIENTIFIC="${MORPION_SCIENTIFIC:-0}"
MORPION_USE_INSTALLED_PACKAGES="${MORPION_USE_INSTALLED_PACKAGES:-0}"
CLUSTER_STOPPED=0
CLUSTER_STOP_FAILED=0
CLUSTER_WORKER_FAILED=0
CLUSTER_TERM_DEADLINE=""
MORPION_PERSISTENT_WORKERS="${MORPION_PERSISTENT_WORKERS:-0}"
MORPION_PERSISTENT_REEVALUATION="${MORPION_PERSISTENT_REEVALUATION:-auto}"
if [[ "$MORPION_PERSISTENT_REEVALUATION" != "auto" && "$MORPION_PERSISTENT_REEVALUATION" != "0" && "$MORPION_PERSISTENT_REEVALUATION" != "1" ]]; then
  echo "MORPION_PERSISTENT_REEVALUATION must be auto, 0 or 1." >&2
  exit 1
fi
if [[ "$MORPION_PERSISTENT_WORKERS" != "0" && "$MORPION_PERSISTENT_WORKERS" != "1" && "$MORPION_PERSISTENT_WORKERS" != "growth" ]]; then
  echo "MORPION_PERSISTENT_WORKERS must be 0, 1 or growth." >&2
  exit 1
fi
require_persistent_monitor() {
if [[ ( "$MORPION_PERSISTENT_WORKERS" != "0" || "$MORPION_PERSISTENT_REEVALUATION" == "1" ) &&
      ( "$MORPION_SCIENTIFIC" != "1" || "$MORPION_CLUSTER_HEADLESS" != "1" ||
        -z "${MORPION_RESOURCE_MONITOR_PID:-}" || -z "${MORPION_RESOURCE_MONITOR_START_TICKS:-}" ) ]]; then
  echo "Persistent workers require the monitored scientific headless launcher." >&2
  exit 1
fi
}
require_persistent_monitor
# SIGKILL is asynchronous; reserve a bounded confirmation phase after TERM grace.
CLUSTER_KILL_CONFIRM_SECONDS=5

# Run identity and local source roots.
# MORPION_WORK_DIR is the self-contained run directory. Change it when starting
# a different production run; keep it off old runs unless intentionally
# resuming them.
MORPION_WORK_DIR="${MORPION_WORK_DIR:-$HOME/oldata/victor/morpion_runs/generic_linoo_fresh_with_bigrun_models_v1}"

# Refuse research destinations before shell startup can create logs or controls.
if [[ -n "${CHIPIRON_TEST_OUTPUT_ROOT:-}" ]]; then
  test_work_root="$(realpath -m -- "$MORPION_WORK_DIR")" || exit 1
  for test_protected_root in "$HOME/morpion_runs" "$HOME/oldata/victor/morpion_runs" "${XDG_DATA_HOME:-$HOME/.local/share}/chipiron"; do
    test_protected_root="$(realpath -m -- "$test_protected_root")" || exit 1
    if [[ "$test_work_root/" == "$test_protected_root/"* ]]; then
      echo "Protected persistence destination selected during tests: $MORPION_WORK_DIR" >&2
      exit 1
    fi
  done
fi
# Test destination guard ends before any startup side effects.
# Repository roots used to build worker PYTHONPATH. Override these only when
# testing another local checkout of one dependency.
ANEMONE_REPO_ROOT="${ANEMONE_REPO_ROOT:-$HOME/oldata/victor/anemone}"
CORAL_REPO_ROOT="${CORAL_REPO_ROOT:-$HOME/oldata/victor/coral}"
ATOMHEART_REPO_ROOT="${ATOMHEART_REPO_ROOT:-$HOME/oldata/victor/atomheart}"
# Python interpreter for all workers. Keep this on the anemone environment
# unless intentionally testing a different environment.
PYTHON_BIN="${PYTHON_BIN:-/home/pompote/oldata/conda_envs/anemone/bin/python}"

# Export and checkpoint formats. `sharded` is the production-safe setting for
# large Morpion trees; change only for compatibility testing.
TRAINING_EXPORT_MODE="${TRAINING_EXPORT_MODE:-sharded}"
RUNTIME_CHECKPOINT_FORMAT="${RUNTIME_CHECKPOINT_FORMAT:-sharded}"
MORPION_EVALUATOR_FAMILY="${MORPION_EVALUATOR_FAMILY:-canonical_linear_mlp_entity_transformer_small}"
MORPION_ALLOW_EVALUATOR_CATALOG_EXTENSION="${MORPION_ALLOW_EVALUATOR_CATALOG_EXTENSION:-1}"

# Worker selection. `all` opens growth, dataset, training, and reevaluation;
# use one of `growth`, `dataset`, `training`, or `reevaluation` for focused
# debugging or partial restarts.
MORPION_CLUSTER_WORKERS="${MORPION_CLUSTER_WORKERS:-all}"
MORPION_CLUSTER_SHOW_RECAP="${MORPION_CLUSTER_SHOW_RECAP:-1}"
MORPION_CLUSTER_RECAP_EVERY_SUCCESS="${MORPION_CLUSTER_RECAP_EVERY_SUCCESS:-1}"
MORPION_CLUSTER_IDLE_LOG_EVERY="${MORPION_CLUSTER_IDLE_LOG_EVERY:-12}"
MORPION_CLUSTER_OPEN_STATUS="${MORPION_CLUSTER_OPEN_STATUS:-1}"
MORPION_CLUSTER_STATUS_REFRESH_SECONDS="${MORPION_CLUSTER_STATUS_REFRESH_SECONDS:-20}"
MORPION_OPERATOR_RICH="${MORPION_OPERATOR_RICH:-auto}"
MORPION_COLOR_RAW_LOGS="${MORPION_COLOR_RAW_LOGS:-0}"
MORPION_GROWTH_SHOW_RECAP="${MORPION_GROWTH_SHOW_RECAP:-1}"

# Optional model seeding. Leave MORPION_SEED_MODELS_FROM_WORK_DIR empty for a
# self-contained run. Set it to another work dir only when bootstrapping a new
# run from that run's `models/` directory. Seeding never copies pipeline state.
MORPION_SEED_MODELS_FROM_WORK_DIR="${MORPION_SEED_MODELS_FROM_WORK_DIR:-}"
# With the default `1`, an existing target `models/` directory is left alone.
# Set to `0` only when you want the script to fail instead of reusing it.
MORPION_SEED_MODELS_IF_MISSING="${MORPION_SEED_MODELS_IF_MISSING:-1}"
# Keep this at `0` for production. Symlinked models can mutate or depend on an
# old run; set to `1` only for deliberate local experiments.
MORPION_ALLOW_SYMLINKED_MODELS="${MORPION_ALLOW_SYMLINKED_MODELS:-0}"
# Allows a fresh-looking work dir to contain a deliberate
# `pipeline/active_model.json`. Keep `1` for seeded fresh runs; use `0` when you
# want any active-model artifact in a fresh dir to be treated as stale state.
MORPION_ALLOW_FRESH_ACTIVE_MODEL="${MORPION_ALLOW_FRESH_ACTIVE_MODEL:-1}"
# These identify the model expected by the startup status line. They do not
# create or select the active model; the pipeline artifact controls that.
MORPION_SEED_ACTIVE_MODEL_GENERATION="${MORPION_SEED_ACTIVE_MODEL_GENERATION:-430}"
MORPION_SEED_ACTIVE_MODEL_EVALUATOR="${MORPION_SEED_ACTIVE_MODEL_EVALUATOR:-mlp_41}"

# Crash-only supervision delays, in seconds. Increase if repeated failures are
# noisy or external resources need longer to settle between retries.
GROWTH_SLEEP_SECONDS="${GROWTH_SLEEP_SECONDS:-2}"
if [[ ! "$GROWTH_SLEEP_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GROWTH_SLEEP_SECONDS must be a positive integer." >&2
  exit 1
fi
DATASET_SLEEP_SECONDS=5
TRAINING_SLEEP_SECONDS=5
REEVALUATION_SLEEP_SECONDS=5

# Growth budget and batching. Lower GROWTH_TREE_BRANCH_LIMIT for smoke tests;
# raise it for longer production runs. The step/save knobs trade throughput
# against checkpoint frequency and recovery granularity.
GROWTH_TREE_BRANCH_LIMIT="${GROWTH_TREE_BRANCH_LIMIT:-1200000}"
GROWTH_MAX_STEPS_PER_CYCLE="${GROWTH_MAX_STEPS_PER_CYCLE:-10}"
if [[ "$MORPION_SCIENTIFIC" == "1" ]]; then
  : "${MORPION_GROWTH_WORKER_MAX_CYCLES:=1}"
fi
MORPION_GROWTH_WORKER_MAX_CYCLES="${MORPION_GROWTH_WORKER_MAX_CYCLES:-20}"
GROWTH_SAVE_AFTER_TREE_GROWTH_FACTOR="${GROWTH_SAVE_AFTER_TREE_GROWTH_FACTOR:-1.2}"
GROWTH_SAVE_AFTER_SECONDS="${GROWTH_SAVE_AFTER_SECONDS:-10}"

# Training worker controls. Leave evaluator names empty to train all configured
# evaluators. Use max rows for quick experiments, and chunk size to trade memory
# for export/training throughput.
MORPION_TRAINING_EVALUATOR_NAMES="${MORPION_TRAINING_EVALUATOR_NAMES:-}"
MORPION_TRAINING_MAX_ROWS="${MORPION_TRAINING_MAX_ROWS:-}"
MORPION_TRAINING_ROW_CHUNK_SIZE="${MORPION_TRAINING_ROW_CHUNK_SIZE:-8192}"
# Diagnostics are small by default. Increase max rows for deeper inspection, or
# set MORPION_SKIP_EVALUATOR_DIAGNOSTICS=1 to skip them during throughput runs.
MORPION_EVALUATOR_DIAGNOSTICS_MAX_ROWS="${MORPION_EVALUATOR_DIAGNOSTICS_MAX_ROWS:-60}"
MORPION_SKIP_EVALUATOR_DIAGNOSTICS="${MORPION_SKIP_EVALUATOR_DIAGNOSTICS:-0}"

# Memory guards. The RAM floor prevents workers from starting risky loads on a
# tight machine. Candidate checkpoint headroom leaves forecast slack around
# checkpoint loads before growth starts.
MORPION_MIN_AVAILABLE_RAM_MB="${MORPION_MIN_AVAILABLE_RAM_MB:-1200}"
MORPION_CANDIDATE_CHECKPOINT_LOAD_HEADROOM_FACTOR="${MORPION_CANDIDATE_CHECKPOINT_LOAD_HEADROOM_FACTOR:-60}"
MORPION_CANDIDATE_CHECKPOINT_LOAD_MIN_HEADROOM_MB="${MORPION_CANDIDATE_CHECKPOINT_LOAD_MIN_HEADROOM_MB:-512}"

# Optional growth memory profiling. Keep disabled in normal production because
# profiling adds overhead; enable temporarily when investigating memory growth.
MORPION_GROWTH_MEMORY_PROFILE="${MORPION_GROWTH_MEMORY_PROFILE:-0}"
MORPION_GROWTH_MEMORY_PROFILE_TOP_N="${MORPION_GROWTH_MEMORY_PROFILE_TOP_N:-20}"
MORPION_GROWTH_MEMORY_PROFILE_SAMPLE_NODES="${MORPION_GROWTH_MEMORY_PROFILE_SAMPLE_NODES:-2000}"

# Growth state eviction. `frontier_cold` with `delta_when_safe` is the current
# production profile: it saves memory while keeping rematerialization bounded.
# Tune depths/windows/cache sizes only when profiling shows a bottleneck.
MORPION_GROWTH_STATE_EVICTION_POLICY="${MORPION_GROWTH_STATE_EVICTION_POLICY:-frontier_cold}"
MORPION_GROWTH_STATE_EVICTION_PAYLOAD_MODE="${MORPION_GROWTH_STATE_EVICTION_PAYLOAD_MODE:-delta_when_safe}"
MORPION_GROWTH_STATE_EVICTION_DELTA_CHAIN_MAX_DEPTH="${MORPION_GROWTH_STATE_EVICTION_DELTA_CHAIN_MAX_DEPTH:-32}"
MORPION_GROWTH_STATE_EVICTION_RECENT_WINDOW="${MORPION_GROWTH_STATE_EVICTION_RECENT_WINDOW:-100}"
MORPION_GROWTH_STATE_REMATERIALIZATION_CACHE_SIZE="${MORPION_GROWTH_STATE_REMATERIALIZATION_CACHE_SIZE:-10000}"
MORPION_GROWTH_STATE_EVICTION_SCAN_INTERVAL_STEPS="${MORPION_GROWTH_STATE_EVICTION_SCAN_INTERVAL_STEPS:-10}"
MORPION_GROWTH_STATE_EVICTION_SCAN_NODE_LIMIT="${MORPION_GROWTH_STATE_EVICTION_SCAN_NODE_LIMIT:-5000}"

# Rollout behavior after opening expansion. The defaults favor legal random
# continuation with reproducibility. Use `none` for unlimited extra steps, or a
# number for bounded smoke tests.
MORPION_ROLLOUT_AFTER_OPENING="${MORPION_ROLLOUT_AFTER_OPENING:-1}"
MORPION_ROLLOUT_MAX_EXTRA_STEPS="${MORPION_ROLLOUT_MAX_EXTRA_STEPS:-none}"
# Safe selector values are the action selector kinds supported by the launcher;
# production currently uses `random_legal_prefer_openable`.
# Example: MORPION_ROLLOUT_ACTION_SELECTOR_KIND=random_legal_prefer_openable
MORPION_ROLLOUT_ACTION_SELECTOR_KIND="${MORPION_ROLLOUT_ACTION_SELECTOR_KIND:-random_legal_prefer_openable}"
MORPION_ROLLOUT_RANDOM_SEED="${MORPION_ROLLOUT_RANDOM_SEED:-0}"
# Set to `1` when rollouts should stop as soon as they reconnect to known tree
# state; keep `0` when exploring through existing nodes is acceptable.
MORPION_ROLLOUT_STOP_ON_EXISTING_NODE="${MORPION_ROLLOUT_STOP_ON_EXISTING_NODE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$MORPION_WORK_DIR/logs"
MODEL_PARAM_PATH="$MORPION_WORK_DIR/models/generation_$(printf "%06d" "$MORPION_SEED_ACTIVE_MODEL_GENERATION")/$MORPION_SEED_ACTIVE_MODEL_EVALUATOR/param.pt"

if [[ "$MORPION_CLUSTER_HEADLESS" != "1" ]] && ! command -v gnome-terminal >/dev/null 2>&1; then
  echo "gnome-terminal is required but was not found in PATH." >&2
  exit 1
fi

# A dead group leader does not imply that its grandchildren have stopped.
# Zombies cannot execute or retain open files; their reaping belongs to init.
worker_groups_running() {
  local pid pgid state group processes
  processes=$(ps -eo pid=,pgid=,stat=) || { echo "Cannot verify worker shutdown" >&2; exit 1; }
  while read -r pid pgid state; do
    case "$state" in Z*|X*) continue ;; esac
    for group in "${CLUSTER_PIDS[@]}"; do
      if [[ "$pgid" == "$group" ]]; then
        echo "[CLUSTER] waiting pid=$pid pgid=$pgid state=$state" >&2
        return 0
      fi
    done
  done <<< "$processes"
  return 1
}

# The optional resource monitor must remain alive, including its exact Linux
# process identity. A reused PID cannot silently orphan a monitored experiment.
resource_monitor_running() {
  local status remainder
  local -a fields
  if [[ -z "${MORPION_RESOURCE_MONITOR_PID:-}" ]]; then return 0; fi
  if ! read -r status < "/proc/$MORPION_RESOURCE_MONITOR_PID/stat"; then return 1; fi
  remainder="${status##*) }"
  read -r -a fields <<< "$remainder"
  [[ "${fields[0]:-Z}" != "Z" && "${fields[0]:-X}" != "X" &&
     -n "${MORPION_RESOURCE_MONITOR_START_TICKS:-}" &&
     "${fields[19]:-}" == "$MORPION_RESOURCE_MONITOR_START_TICKS" ]]
}

# Convert the inherited monotonic endpoint to a conservative shell-clock bound.
# Capture SECONDS before the helper; floor and one second cover its coarse tick.
# Only shutdown uses this helper: no new interpreter polling during useful work.
cluster_wait_deadline() {
  local began="$SECONDS" remaining
  if [[ -z "${MORPION_CLUSTER_ABSOLUTE_DEADLINE:-}" ]]; then
    echo "$((began + $1))"
    # Inside a signal trap, a bare return inherits the interrupted command status.
    return 0
  fi
  remaining=$("$PYTHON_BIN" -I -B -c '
import math, os, sys, time
absolute=float(os.environ["MORPION_CLUSTER_ABSOLUTE_DEADLINE"])
assert math.isfinite(absolute)
now=time.monotonic()
deadline=min(now+float(sys.argv[1]),absolute-float(sys.argv[2]))
assert math.isfinite(deadline)
print(max(0,math.floor(deadline-now)-1))
' "$1" "$2") || return 1
  echo "$((began + remaining))"
}

stop_headless_workers() {
  local pid deadline alive status
  if [[ "$CLUSTER_STOPPED" == "1" ]]; then return; fi
  CLUSTER_STOPPED=1
  trap '' INT TERM
  echo "[CLUSTER] stopping worker groups; recovering later uses persisted checkpoints"
  for pid in "${CLUSTER_PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  if ! deadline=$(cluster_wait_deadline "$MORPION_CLUSTER_STOP_GRACE_SECONDS" 25); then
    CLUSTER_STOP_FAILED=1
    deadline="$SECONDS"
  fi
  if [[ -n "${MORPION_CLUSTER_ABSOLUTE_DEADLINE:-}" && -n "$CLUSTER_TERM_DEADLINE" ]] && (( CLUSTER_TERM_DEADLINE < deadline )); then
    deadline="$CLUSTER_TERM_DEADLINE"
  fi
  while (( SECONDS < deadline )); do
    alive=0
    for pid in "${CLUSTER_PIDS[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
    done
    if [[ "$alive" == "0" ]]; then break; fi
    sleep 1
  done
  if [[ -n "${MORPION_SUPERVISOR_SHUTDOWN_FD:-}" ]] && worker_groups_running; then
    CLUSTER_STOP_FAILED=1
  fi
  for pid in "${CLUSTER_PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  if ! deadline=$(cluster_wait_deadline "$CLUSTER_KILL_CONFIRM_SECONDS" 20); then
    CLUSTER_STOP_FAILED=1
    deadline="$SECONDS"
  fi
  while worker_groups_running; do
    if (( SECONDS >= deadline )); then
      echo "[CLUSTER] ERROR: worker group still running after SIGKILL; shutdown unconfirmed" >&2
      exit 1
    fi
    sleep 0.05
  done
  for pid in "${CLUSTER_PIDS[@]}"; do
    status=0
    wait "$pid" 2>/dev/null || status=$?
    if [[ -n "${MORPION_SUPERVISOR_SHUTDOWN_FD:-}" && "$status" != "0" && "$status" != "143" ]]; then
      CLUSTER_WORKER_FAILED=1
    fi
  done
  echo "[CLUSTER] all worker groups stopped"
  # Created by this supervisor only; never touch default/shared reader caches.
  if [[ -n "$CLUSTER_CACHE_ROOT" && -z "${MORPION_CLUSTER_ABSOLUTE_DEADLINE:-}" ]]; then rm -rf -- "$CLUSTER_CACHE_ROOT"; fi
}

# Only the monitor/supervisor share this endpoint. Workers close it before exec.
# The monitor checks the live shell identity and acknowledges BEFORE any TERM.
supervisor_shutdown_intent() {
  if [[ -z "${MORPION_SUPERVISOR_SHUTDOWN_FD:-}" ]]; then return 0; fi
  # Preserve the foreground ACK helper and its original supervisor identity.
  # The coarse pre-helper clock conservatively includes ACK/startup in TERM grace.
  CLUSTER_TERM_DEADLINE=$((SECONDS + MORPION_CLUSTER_STOP_GRACE_SECONDS))
  "$PYTHON_BIN" -I -B -c '
import json, math, os, socket, time
from pathlib import Path
pid=os.getppid()
fields=Path(f"/proc/{pid}/stat").read_text().rsplit(") ",1)[1].split()
grace=int(os.environ["MORPION_CLUSTER_STOP_GRACE_SECONDS"])
record={"schema_version":1,"reason":"supervisor_deadline",
 "monitor_session":os.environ["MORPION_RESOURCE_MONITOR_SESSION"],
 "monitor_pid":int(os.environ["MORPION_RESOURCE_MONITOR_PID"]),
 "monitor_start_ticks":os.environ["MORPION_RESOURCE_MONITOR_START_TICKS"],
 "supervisor_pid":pid,"supervisor_start_ticks":fields[19],"supervisor_session":int(fields[3]),
 "boot":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
 "pid_namespace":os.readlink("/proc/self/ns/pid"),"requested_monotonic_s":time.monotonic(),
 "limit_seconds":int(os.environ["MORPION_CLUSTER_MAX_SECONDS"]),"grace_seconds":grace}
with socket.socket(fileno=int(os.environ["MORPION_SUPERVISOR_SHUTDOWN_FD"])) as control:
 requested=record["requested_monotonic_s"]
 absolute=os.environ.get("MORPION_CLUSTER_ABSOLUTE_DEADLINE")
 ack_deadline=requested+grace+5
 if absolute is not None:
  absolute=float(absolute)
  assert math.isfinite(absolute)
  ack_deadline=min(requested+5,absolute-grace-25)
 def remaining():
  value=ack_deadline-time.monotonic()
  if value<=0:raise TimeoutError("Original shutdown acknowledgement deadline exhausted")
  return value
 control.settimeout(remaining())
 control.sendall(json.dumps(record).encode()+b"\n")
 acknowledgement=bytearray()
 while len(acknowledgement)<3:
  control.settimeout(remaining())
  fragment=control.recv(3-len(acknowledgement))
  if not fragment:raise RuntimeError("Shutdown acknowledgement closed")
  acknowledgement.extend(fragment)
 if acknowledgement!=b"ok\n":raise RuntimeError("Shutdown intent was not acknowledged")
'
}

if [[ "$MORPION_CLUSTER_HEADLESS" == "1" ]]; then
  if [[ ! "$MORPION_CLUSTER_MAX_SECONDS" =~ ^[1-9][0-9]*$ ||
        ! "$MORPION_CLUSTER_STOP_GRACE_SECONDS" =~ ^[1-9][0-9]*$ ]] ||
      (( MORPION_CLUSTER_MAX_SECONDS + MORPION_CLUSTER_STOP_GRACE_SECONDS + CLUSTER_KILL_CONFIRM_SECONDS > 43200 )); then
    echo "Headless active time plus stop grace and kill confirmation must be positive and at most 43200 seconds." >&2
    exit 1
  fi
  command -v setsid >/dev/null || exit 1
  command -v flock >/dev/null || exit 1
  mkdir -p "$MORPION_WORK_DIR"
  exec 9>"$MORPION_WORK_DIR/.cluster.lock"
  flock -n 9 || { echo "Cluster already running in $MORPION_WORK_DIR" >&2; exit 1; }
  if [[ "$MORPION_SCIENTIFIC" == "1" ]]; then
    CLUSTER_CACHE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/morpion-readers.XXXXXXXX") || exit 1
    echo "[CLUSTER] private_reader_cache=$CLUSTER_CACHE_ROOT"
  fi
  CLUSTER_DEADLINE=$((SECONDS + MORPION_CLUSTER_MAX_SECONDS))
  export MORPION_CLUSTER_MAX_SECONDS MORPION_CLUSTER_STOP_GRACE_SECONDS
  trap 'stop_headless_workers; if [[ "$CLUSTER_STOP_FAILED" == "1" ]]; then exit 124; fi; if [[ "$CLUSTER_WORKER_FAILED" == "1" ]]; then exit 1; fi; exit 130' INT
  trap 'stop_headless_workers; if [[ "$CLUSTER_STOP_FAILED" == "1" ]]; then exit 124; fi; if [[ "$CLUSTER_WORKER_FAILED" == "1" ]]; then exit 1; fi; exit 143' TERM
  trap stop_headless_workers EXIT
fi

should_launch_worker() {
  local name="$1"
  [[ "$MORPION_CLUSTER_WORKERS" == "all" || "$MORPION_CLUSTER_WORKERS" == "$name" ]]
}

validate_worker_selection() {
  case "$MORPION_CLUSTER_WORKERS" in
    all|growth|dataset|training|reevaluation)
      ;;
    *)
      echo "Invalid MORPION_CLUSTER_WORKERS=$MORPION_CLUSTER_WORKERS; expected all, growth, dataset, training, or reevaluation." >&2
      exit 1
      ;;
  esac
}

seed_models_if_requested() {
  local source_models
  local target_models
  if [[ -z "$MORPION_SEED_MODELS_FROM_WORK_DIR" ]]; then
    return
  fi
  if ! command -v rsync >/dev/null 2>&1; then
    echo "rsync is required for MORPION_SEED_MODELS_FROM_WORK_DIR but was not found in PATH." >&2
    exit 1
  fi
  source_models="$MORPION_SEED_MODELS_FROM_WORK_DIR/models"
  target_models="$MORPION_WORK_DIR/models"
  if [[ ! -d "$source_models" ]]; then
    echo "Seed models source does not exist: $source_models" >&2
    exit 1
  fi
  if [[ -L "$target_models" ]]; then
    if [[ "$MORPION_ALLOW_SYMLINKED_MODELS" != "1" ]]; then
      echo "Refusing to launch: $target_models is a symlink. Use a real copy to avoid mutating the old run." >&2
      exit 1
    fi
    echo "[seed-models] allowing symlinked models because MORPION_ALLOW_SYMLINKED_MODELS=1: $target_models" >&2
    return
  fi
  if [[ -e "$target_models" ]]; then
    if [[ "$MORPION_SEED_MODELS_IF_MISSING" == "1" ]]; then
      echo "[seed-models] target models already exist; not overwriting: $target_models"
      return
    fi
    echo "Target models already exist: $target_models. Refusing to overwrite." >&2
    exit 1
  fi
  mkdir -p "$MORPION_WORK_DIR"
  echo "[seed-models] copying models from $source_models/ to $target_models/"
  rsync -a --info=progress2 "$source_models/" "$target_models/"
}

refuse_stale_active_model_for_fresh_run() {
  local active_model_path="$MORPION_WORK_DIR/pipeline/active_model.json"
  if [[ ! -f "$active_model_path" ]]; then
    return
  fi
  if [[ -f "$MORPION_WORK_DIR/run_state.json" ]]; then
    return
  fi
  if [[ -f "$MORPION_WORK_DIR/history.jsonl" ]]; then
    return
  fi
  if [[ -f "$MORPION_WORK_DIR/latest_status.json" ]]; then
    return
  fi
  if [[ "$MORPION_ALLOW_FRESH_ACTIVE_MODEL" == "1" ]]; then
    validate_fresh_active_model "$active_model_path"
    return
  fi
  echo "Refusing to launch: found $active_model_path in a fresh-looking work dir with no run_state/history/latest status." >&2
  echo "Remove stale pipeline state before a fresh tree run:" >&2
  echo "  rm -rf \"$MORPION_WORK_DIR/pipeline\" \"$MORPION_WORK_DIR/bootstrap_config.json\" \"$MORPION_WORK_DIR/launcher_process_state.json\"" >&2
  echo "Or move models aside and reset the work dir." >&2
  exit 1
}

validate_fresh_active_model() {
  local active_model_path="$1"
  local validation_output
  if ! validation_output="$("$PYTHON_BIN" - "$MORPION_WORK_DIR" "$active_model_path" <<'PY'
import json
import pathlib
import sys

work_dir = pathlib.Path(sys.argv[1])
active_model_path = pathlib.Path(sys.argv[2])

def fail(message: str) -> None:
    print(f"Invalid seeded active model: {message}", file=sys.stderr)
    raise SystemExit(1)

try:
    payload = json.loads(active_model_path.read_text(encoding="utf-8"))
except json.JSONDecodeError as exc:
    fail(f"{active_model_path} is not valid JSON: {exc}")

if not isinstance(payload, dict):
    fail(f"{active_model_path} must contain a JSON object")

evaluator_name = payload.get("evaluator_name")
generation = payload.get("generation")
model_bundle_path = payload.get("model_bundle_path")
updated_at_utc = payload.get("updated_at_utc")

if not isinstance(evaluator_name, str):
    fail("field `evaluator_name` must be a string")
if isinstance(generation, bool) or not isinstance(generation, int):
    fail("field `generation` must be an integer")
if not isinstance(model_bundle_path, str):
    fail("field `model_bundle_path` must be a string")
if not isinstance(updated_at_utc, str):
    fail("field `updated_at_utc` must be a string")

bundle_path = pathlib.PurePosixPath(model_bundle_path)
if bundle_path.is_absolute():
    fail("field `model_bundle_path` must be relative")
if ".." in bundle_path.parts:
    fail("field `model_bundle_path` must not contain '..'")

param_path = work_dir / pathlib.Path(*bundle_path.parts) / "param.pt"
if not param_path.is_file():
    fail(f"model parameter file does not exist: {param_path}")

print(f"{evaluator_name}\t{generation}\t{model_bundle_path}")
PY
  )"; then
    exit 1
  fi
  IFS=$'\t' read -r seeded_evaluator seeded_generation seeded_bundle_path <<< "$validation_output"
  echo "[seed-models] seeded active model accepted evaluator=$seeded_evaluator generation=$seeded_generation model_bundle_path=$seeded_bundle_path"
}

validate_worker_selection
seed_models_if_requested
refuse_stale_active_model_for_fresh_run
if [[ -L "$MORPION_WORK_DIR/models" && "$MORPION_ALLOW_SYMLINKED_MODELS" != "1" ]]; then
  echo "Refusing to launch: $MORPION_WORK_DIR/models is a symlink. Use a real copy to avoid mutating the old run." >&2
  exit 1
fi

launch_worker_terminal() {
  local worker_name="$1"
  local sleep_seconds="$2"
  local extra_prefix="$3"
  local launcher_args="$4"
  local log_name="$5"
  local startup_message="$6"
  local persistent="$MORPION_PERSISTENT_WORKERS"
  if [[ "$persistent" == "growth" ]]; then
    persistent=0
    if [[ "$worker_name" == "GROWTH" ]]; then persistent=1; fi
  fi
  if [[ "$worker_name" == "REEVALUATION" && "$MORPION_PERSISTENT_REEVALUATION" == "1" ]]; then persistent=1; fi
  local command source_path cache_args="" cache_setup="" cache_rotate=""
  if [[ "$MORPION_SCIENTIFIC" == "1" ]]; then
    startup_message="[$worker_name] work_dir=$MORPION_WORK_DIR\n[$worker_name] protocol=closed-scientific-v2; configuration=bootstrap_config.json + control.json; evaluator=committed run_state; checkpoint shard rows=1024"
  fi
  source_path="$CORAL_REPO_ROOT/src:$ATOMHEART_REPO_ROOT/src:$ANEMONE_REPO_ROOT/src:$REPO_ROOT/src"
  if [[ "$MORPION_USE_INSTALLED_PACKAGES" == "1" ]]; then source_path=""; fi
  if [[ -n "$CLUSTER_CACHE_ROOT" && ( "$worker_name" == "DATASET" || "$worker_name" == "REEVALUATION" ) ]]; then
    cache_args="--reader-cache-dir '$CLUSTER_CACHE_ROOT/$worker_name'"
    # Both stages are synchronous, with no inference/export subprocesses. The
    # preceding pipeline has been waited before rotating its private source scope.
    # Dataset consumes one source once; Reevaluation retains its current source
    # between calls (including idle/pending-patch polls).
    cache_setup="last_source=''"
    if [[ "$worker_name" == "REEVALUATION" ]]; then
      cache_rotate="source=\$(\"$PYTHON_BIN\" -m chipiron.environments.morpion.bootstrap.reevaluation_reader_source '$MORPION_WORK_DIR') || exit 1
if [[ \"\$source\" != \"\$last_source\" ]]; then rm -rf -- '$CLUSTER_CACHE_ROOT/$worker_name'; last_source=\$source; fi"
    else
      cache_rotate="rm -rf -- '$CLUSTER_CACHE_ROOT/$worker_name'"
    fi
  fi
  local worker_stop_trap='echo; echo "worker stopped; terminal kept open"; exec bash'
  if [[ "$MORPION_CLUSTER_HEADLESS" == "1" ]]; then worker_stop_trap='exit 143'; fi
  if [[ "$persistent" == "1" ]]; then
    # One Python lifetime; failures end this group. The existing supervisor
    # stops every group before cache cleanup or an explicit monitored restart.
    command=$(cat <<EOF
cd "$REPO_ROOT" &&
export PYTHONPATH="$source_path" &&
export MORPION_WORK_DIR="$MORPION_WORK_DIR" &&
export MORPION_OPERATOR_RICH="$MORPION_OPERATOR_RICH" &&
export MORPION_COLOR_RAW_LOGS="$MORPION_COLOR_RAW_LOGS" &&
export MORPION_SUPERVISED_WORKER=1 &&
mkdir -p "$LOG_DIR" &&
${extra_prefix}exec "$PYTHON_BIN" -m chipiron.environments.morpion.bootstrap.launcher --work-dir "$MORPION_WORK_DIR" --persistent-worker --worker-poll-seconds "$sleep_seconds" ${launcher_args} ${cache_args} >> "$LOG_DIR/$log_name" 2>&1
EOF
)
  else
  command=$(cat <<EOF
cd "$REPO_ROOT" &&
export PYTHONPATH="$source_path" &&
export MORPION_WORK_DIR="$MORPION_WORK_DIR" &&
export MORPION_OPERATOR_RICH="$MORPION_OPERATOR_RICH" &&
export MORPION_COLOR_RAW_LOGS="$MORPION_COLOR_RAW_LOGS" &&
export MORPION_GROWTH_WORKER_MAX_CYCLES="$MORPION_GROWTH_WORKER_MAX_CYCLES" &&
export MORPION_GROWTH_SHOW_RECAP="$MORPION_GROWTH_SHOW_RECAP" &&
mkdir -p "$LOG_DIR" &&
trap '$worker_stop_trap' INT TERM &&
printf '%b\n' "$startup_message" &&
echo "[$worker_name] python_bin=$PYTHON_BIN" &&
which python &&
"$PYTHON_BIN" - <<'PY' &&
import anemone, atomheart, chipiron, coral
print("anemone:", anemone.__file__)
print("atomheart:", atomheart.__file__)
print("chipiron:", chipiron.__file__)
print("coral:", coral.__file__)
PY
idle_checks=0
$cache_setup
while true; do
  $cache_rotate
  if [[ "$worker_name" == "GROWTH" && "$MORPION_GROWTH_SHOW_RECAP" == "1" ]]; then
    "$PYTHON_BIN" -m chipiron.environments.morpion.bootstrap.growth_recap --work-dir "$MORPION_WORK_DIR" --worker-max-cycles "$MORPION_GROWTH_WORKER_MAX_CYCLES" || true
  fi
  ${extra_prefix}"$PYTHON_BIN" -m chipiron.environments.morpion.bootstrap.launcher --work-dir "$MORPION_WORK_DIR" --pipeline-mode artifact_pipeline --training-export-mode "$TRAINING_EXPORT_MODE" ${launcher_args} ${cache_args} 2>&1 | tee -a "$LOG_DIR/$log_name"
  status=\${PIPESTATUS[0]}
  if [[ "$worker_name" == "GROWTH" && "\$status" -eq 0 ]] && "$PYTHON_BIN" -c '
import json, os, pathlib, sys, time
p = pathlib.Path(sys.argv[1])
deadline = os.environ.get("MORPION_GROWTH_HARD_DEADLINE")
reserved = deadline is not None and time.monotonic() >= float(deadline) - float(os.environ["MORPION_GROWTH_FINALIZATION_SECONDS"])
exhausted = p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("metadata", {}).get("growth_status") == "growth_budget_already_exhausted"
sys.exit(0 if reserved or exhausted else 1)
' "$MORPION_WORK_DIR/run_state.json"; then
    echo "[$worker_name] worker exited with status \$status; growth_budget_already_exhausted or managed finalization reserve; not restarting"
    break
  fi
  if [[ "\$status" -ne 0 ]]; then
    if [[ "$MORPION_CLUSTER_HEADLESS" == "1" ]]; then
      echo "[$worker_name] ERROR worker exited status=\$status; ending group for supervised shutdown"
      exit "\$status"
    fi
    echo "[$worker_name] ERROR worker exited status=\$status; restarting in $sleep_seconds s"
    sleep $sleep_seconds
    continue
  fi
  idle_checks=\$((idle_checks + 1))
  if [[ "$worker_name" == "TRAINING" ]]; then
    if [[ "$MORPION_CLUSTER_SHOW_RECAP" == "1" && ( "$MORPION_CLUSTER_RECAP_EVERY_SUCCESS" == "1" || "\$idle_checks" -eq 1 || \$((idle_checks % $MORPION_CLUSTER_IDLE_LOG_EVERY)) -eq 0 ) ]]; then
      "$PYTHON_BIN" -m chipiron.environments.morpion.bootstrap.training_recap --work-dir "$MORPION_WORK_DIR" --all-evaluators || true
    fi
    if (( idle_checks == 1 || idle_checks % $MORPION_CLUSTER_IDLE_LOG_EVERY == 0 )); then
      echo "[TRAINING] idle; no new training claim; restarting in $sleep_seconds s"
    fi
    sleep $sleep_seconds
    continue
  fi
  if [[ "$worker_name" == "REEVALUATION" ]]; then
    if (( idle_checks == 1 || idle_checks % $MORPION_CLUSTER_IDLE_LOG_EVERY == 0 )); then
      echo "[REEVALUATION] idle; next check in $sleep_seconds s"
    fi
    sleep $sleep_seconds
    continue
  fi
  if (( idle_checks == 1 || idle_checks % $MORPION_CLUSTER_IDLE_LOG_EVERY == 0 )); then
    echo "[$worker_name] idle; next check in $sleep_seconds s"
  fi
  sleep $sleep_seconds
done
EOF
)
  fi

  if [[ "$MORPION_CLUSTER_HEADLESS" == "1" ]]; then
    (
      if [[ -n "${MORPION_SUPERVISOR_SHUTDOWN_FD:-}" ]]; then
        exec {MORPION_SUPERVISOR_SHUTDOWN_FD}>&-
        unset MORPION_SUPERVISOR_SHUTDOWN_FD
      fi
      exec setsid bash -lc "$command"
    ) &
    CLUSTER_PIDS+=("$!")
    if [[ "$persistent" == "1" ]]; then PERSISTENT_PIDS+=("$!"); fi
    echo "[CLUSTER] $worker_name process_group=$!"
  else
    gnome-terminal --title="$worker_name" -- bash -lc "$command"
  fi
}

launch_status_terminal() {
  local command
  command=$(cat <<EOF
cd "$REPO_ROOT" &&
export PYTHONPATH="$CORAL_REPO_ROOT/src:$ATOMHEART_REPO_ROOT/src:$ANEMONE_REPO_ROOT/src:$REPO_ROOT/src:\${PYTHONPATH:-}" &&
export MORPION_WORK_DIR="$MORPION_WORK_DIR" &&
export MORPION_OPERATOR_RICH="$MORPION_OPERATOR_RICH" &&
export MORPION_COLOR_RAW_LOGS="$MORPION_COLOR_RAW_LOGS" &&
echo "[STATUS] work_dir=$MORPION_WORK_DIR" &&
echo "[STATUS] refresh_seconds=$MORPION_CLUSTER_STATUS_REFRESH_SECONDS" &&
trap 'echo; echo "[STATUS] stopped; terminal kept open"; exec bash' INT TERM &&
"$PYTHON_BIN" -m chipiron.environments.morpion.bootstrap.training_recap --work-dir "$MORPION_WORK_DIR" --all-evaluators --watch "$MORPION_CLUSTER_STATUS_REFRESH_SECONDS" --clear
EOF
)

  gnome-terminal \
    --title="STATUS" \
    -- bash -lc "$command"
}

ROLLOUT_ARGS="--rollout-max-extra-steps $MORPION_ROLLOUT_MAX_EXTRA_STEPS --rollout-action-selector-kind $MORPION_ROLLOUT_ACTION_SELECTOR_KIND --rollout-random-seed $MORPION_ROLLOUT_RANDOM_SEED"
if [[ "$MORPION_ROLLOUT_AFTER_OPENING" == "1" ]]; then
  ROLLOUT_ARGS="$ROLLOUT_ARGS --rollout-after-opening"
fi
if [[ "$MORPION_ROLLOUT_STOP_ON_EXISTING_NODE" == "1" ]]; then
  ROLLOUT_ARGS="$ROLLOUT_ARGS --rollout-stop-on-existing-node"
fi

RAM_GUARD_ARGS=""
if [[ -n "$MORPION_MIN_AVAILABLE_RAM_MB" ]]; then
  RAM_GUARD_ARGS="--min-available-ram-mb $MORPION_MIN_AVAILABLE_RAM_MB"
fi
EVALUATOR_CATALOG_ARGS="--evaluator-family $MORPION_EVALUATOR_FAMILY"
if [[ "$MORPION_ALLOW_EVALUATOR_CATALOG_EXTENSION" == "1" ]]; then
  EVALUATOR_CATALOG_ARGS="$EVALUATOR_CATALOG_ARGS --allow-evaluator-catalog-extension"
fi
GROWTH_PROFILE_ARGS=""
if [[ "$MORPION_GROWTH_MEMORY_PROFILE" == "1" ]]; then
  GROWTH_PROFILE_ARGS="--growth-memory-profile --growth-memory-profile-top-n $MORPION_GROWTH_MEMORY_PROFILE_TOP_N --growth-memory-profile-sample-nodes $MORPION_GROWTH_MEMORY_PROFILE_SAMPLE_NODES"
fi

GROWTH_STATE_EVICTION_ARGS="--growth-state-eviction-policy $MORPION_GROWTH_STATE_EVICTION_POLICY --growth-state-eviction-payload-mode $MORPION_GROWTH_STATE_EVICTION_PAYLOAD_MODE --growth-state-eviction-delta-chain-max-depth $MORPION_GROWTH_STATE_EVICTION_DELTA_CHAIN_MAX_DEPTH --growth-state-eviction-recent-window $MORPION_GROWTH_STATE_EVICTION_RECENT_WINDOW --growth-state-rematerialization-cache-size $MORPION_GROWTH_STATE_REMATERIALIZATION_CACHE_SIZE --growth-state-eviction-scan-interval-steps $MORPION_GROWTH_STATE_EVICTION_SCAN_INTERVAL_STEPS --growth-state-eviction-scan-node-limit $MORPION_GROWTH_STATE_EVICTION_SCAN_NODE_LIMIT"
RUNTIME_CHECKPOINT_ARGS="--runtime-checkpoint-format $RUNTIME_CHECKPOINT_FORMAT"
GROWTH_ARGS="--pipeline-stage growth $RUNTIME_CHECKPOINT_ARGS --tree-branch-limit $GROWTH_TREE_BRANCH_LIMIT --max-growth-steps-per-cycle $GROWTH_MAX_STEPS_PER_CYCLE --max-cycles $MORPION_GROWTH_WORKER_MAX_CYCLES --save-after-tree-growth-factor $GROWTH_SAVE_AFTER_TREE_GROWTH_FACTOR --save-after-seconds $GROWTH_SAVE_AFTER_SECONDS --candidate-checkpoint-load-headroom-factor $MORPION_CANDIDATE_CHECKPOINT_LOAD_HEADROOM_FACTOR --candidate-checkpoint-load-min-headroom-mb $MORPION_CANDIDATE_CHECKPOINT_LOAD_MIN_HEADROOM_MB $GROWTH_STATE_EVICTION_ARGS $ROLLOUT_ARGS $RAM_GUARD_ARGS $GROWTH_PROFILE_ARGS $EVALUATOR_CATALOG_ARGS"
DATASET_ARGS="--pipeline-stage dataset_worker $RUNTIME_CHECKPOINT_ARGS $GROWTH_STATE_EVICTION_ARGS $ROLLOUT_ARGS $RAM_GUARD_ARGS $EVALUATOR_CATALOG_ARGS"
TRAINING_ARGS="--pipeline-stage training_worker $RUNTIME_CHECKPOINT_ARGS --training-row-chunk-size $MORPION_TRAINING_ROW_CHUNK_SIZE --evaluator-diagnostics-max-rows $MORPION_EVALUATOR_DIAGNOSTICS_MAX_ROWS $GROWTH_STATE_EVICTION_ARGS $ROLLOUT_ARGS $RAM_GUARD_ARGS $EVALUATOR_CATALOG_ARGS"
REEVALUATION_ARGS="--pipeline-stage reevaluation --quiet-worker-startup $RUNTIME_CHECKPOINT_ARGS $GROWTH_STATE_EVICTION_ARGS $ROLLOUT_ARGS $RAM_GUARD_ARGS $EVALUATOR_CATALOG_ARGS"
if [[ -n "$MORPION_TRAINING_EVALUATOR_NAMES" ]]; then
  TRAINING_ARGS="$TRAINING_ARGS --training-evaluator-names $MORPION_TRAINING_EVALUATOR_NAMES"
fi
if [[ -n "$MORPION_TRAINING_MAX_ROWS" ]]; then
  TRAINING_ARGS="$TRAINING_ARGS --training-max-rows $MORPION_TRAINING_MAX_ROWS"
fi
if [[ "$MORPION_SKIP_EVALUATOR_DIAGNOSTICS" == "1" ]]; then
  TRAINING_ARGS="$TRAINING_ARGS --skip-evaluator-diagnostics"
fi

if [[ "$MORPION_SCIENTIFIC" == "1" ]]; then
  if [[ "$MORPION_CLUSTER_HEADLESS" != "1" ]]; then
    echo "Scientific experiments require bounded headless supervision." >&2
    exit 1
  fi
  if [[ ! -f "$MORPION_WORK_DIR/run_state.json" ]]; then
    echo "Initialize explicitly before starting scientific workers; no fresh fallback." >&2
    exit 1
  fi
  # A bounded scientific invocation releases ownership regularly. Learners wait
  # at their existing admission/publication boundaries instead of discarding work.
  export MORPION_WORKER_OWNERSHIP_WAIT_SECONDS="${MORPION_WORKER_OWNERSHIP_WAIT_SECONDS:-60}"
  GROWTH_ARGS="--scientific --pipeline-stage growth --max-cycles $MORPION_GROWTH_WORKER_MAX_CYCLES"
  DATASET_ARGS="--scientific --pipeline-stage dataset_worker"
  TRAINING_ARGS="--scientific --pipeline-stage training_worker --training-row-chunk-size $MORPION_TRAINING_ROW_CHUNK_SIZE --skip-evaluator-diagnostics"
  # Read the recorded policy, never replace an older run's 256-row setting with
  # this revision's fresh default. Native admission validates the complete policy.
  REEVALUATION_CHUNK_ROWS=256
  if [[ -f "$MORPION_WORK_DIR/bootstrap_config.json" ]]; then
    REEVALUATION_CHUNK_ROWS=$("$PYTHON_BIN" -I -B -c '
import json,sys
p=json.load(open(sys.argv[1]))["metadata"].get("reevaluation_queue_v1")
n=256 if p is None else p["chunk_rows"]
assert type(n) is int and n > 0
print(n if p is not None else 0)
' "$MORPION_WORK_DIR/bootstrap_config.json") || exit 1
    if [[ "$REEVALUATION_CHUNK_ROWS" != "0" ]]; then
      if [[ "$MORPION_PERSISTENT_REEVALUATION" == "auto" ]]; then MORPION_PERSISTENT_REEVALUATION=1; fi
    else
      REEVALUATION_CHUNK_ROWS=256
    fi
  fi
  REEVALUATION_ARGS="--scientific --pipeline-stage reevaluation --reevaluation-max-nodes-per-patch ${MORPION_REEVALUATION_MAX_NODES_PER_PATCH:-$REEVALUATION_CHUNK_ROWS}"
  require_persistent_monitor
fi

if should_launch_worker growth; then
  launch_worker_terminal "GROWTH" "$GROWTH_SLEEP_SECONDS" "" "$GROWTH_ARGS" "growth.log" "[GROWTH] work_dir=$MORPION_WORK_DIR\n[GROWTH] anemone_repo_root=$ANEMONE_REPO_ROOT\n[GROWTH] coral_repo_root=$CORAL_REPO_ROOT\n[GROWTH] atomheart_repo_root=$ATOMHEART_REPO_ROOT\n[GROWTH] training_export_mode=$TRAINING_EXPORT_MODE\n[GROWTH] runtime_checkpoint_format=$RUNTIME_CHECKPOINT_FORMAT\n[GROWTH] min_available_ram_mb=${MORPION_MIN_AVAILABLE_RAM_MB:-disabled}\n[GROWTH] memory_profile=$MORPION_GROWTH_MEMORY_PROFILE\n[GROWTH] memory_profile_top_n=$MORPION_GROWTH_MEMORY_PROFILE_TOP_N\n[GROWTH] memory_profile_sample_nodes=$MORPION_GROWTH_MEMORY_PROFILE_SAMPLE_NODES\n[GROWTH] candidate_checkpoint_load_headroom_factor=$MORPION_CANDIDATE_CHECKPOINT_LOAD_HEADROOM_FACTOR\n[GROWTH] candidate_checkpoint_load_min_headroom_mb=$MORPION_CANDIDATE_CHECKPOINT_LOAD_MIN_HEADROOM_MB\n[GROWTH] tree_branch_limit=$GROWTH_TREE_BRANCH_LIMIT\n[GROWTH] max_growth_steps_per_cycle=$GROWTH_MAX_STEPS_PER_CYCLE\n[GROWTH] worker_max_cycles=$MORPION_GROWTH_WORKER_MAX_CYCLES\n[GROWTH] save_after_tree_growth_factor=$GROWTH_SAVE_AFTER_TREE_GROWTH_FACTOR\n[GROWTH] save_after_seconds=$GROWTH_SAVE_AFTER_SECONDS\n[GROWTH] state_eviction_policy=$MORPION_GROWTH_STATE_EVICTION_POLICY\n[GROWTH] state_eviction_payload_mode=$MORPION_GROWTH_STATE_EVICTION_PAYLOAD_MODE\n[GROWTH] state_eviction_delta_chain_max_depth=$MORPION_GROWTH_STATE_EVICTION_DELTA_CHAIN_MAX_DEPTH\n[GROWTH] state_eviction_recent_window=$MORPION_GROWTH_STATE_EVICTION_RECENT_WINDOW\n[GROWTH] state_rematerialization_cache_size=$MORPION_GROWTH_STATE_REMATERIALIZATION_CACHE_SIZE\n[GROWTH] state_eviction_scan_interval_steps=$MORPION_GROWTH_STATE_EVICTION_SCAN_INTERVAL_STEPS\n[GROWTH] state_eviction_scan_node_limit=$MORPION_GROWTH_STATE_EVICTION_SCAN_NODE_LIMIT\n[GROWTH] seed_models_from=${MORPION_SEED_MODELS_FROM_WORK_DIR:-disabled}\n[GROWTH] seed_model_param_exists=$(if [[ -f "$MODEL_PARAM_PATH" ]]; then echo yes; else echo no; fi) path=$MODEL_PARAM_PATH\n[GROWTH] rollout: enabled=$MORPION_ROLLOUT_AFTER_OPENING max_extra_steps=$MORPION_ROLLOUT_MAX_EXTRA_STEPS action_selector=$MORPION_ROLLOUT_ACTION_SELECTOR_KIND random_seed=$MORPION_ROLLOUT_RANDOM_SEED stop_on_existing_node=$MORPION_ROLLOUT_STOP_ON_EXISTING_NODE"
fi
if should_launch_worker dataset; then
  launch_worker_terminal "DATASET" "$DATASET_SLEEP_SECONDS" "" "$DATASET_ARGS" "dataset.log" "[DATASET] work_dir=$MORPION_WORK_DIR\n[DATASET] anemone_repo_root=$ANEMONE_REPO_ROOT\n[DATASET] coral_repo_root=$CORAL_REPO_ROOT\n[DATASET] atomheart_repo_root=$ATOMHEART_REPO_ROOT\n[DATASET] training_export_mode=$TRAINING_EXPORT_MODE\n[DATASET] min_available_ram_mb=${MORPION_MIN_AVAILABLE_RAM_MB:-disabled}\n[DATASET] rollout: enabled=$MORPION_ROLLOUT_AFTER_OPENING max_extra_steps=$MORPION_ROLLOUT_MAX_EXTRA_STEPS action_selector=$MORPION_ROLLOUT_ACTION_SELECTOR_KIND random_seed=$MORPION_ROLLOUT_RANDOM_SEED stop_on_existing_node=$MORPION_ROLLOUT_STOP_ON_EXISTING_NODE"
fi
if should_launch_worker training; then
  launch_worker_terminal "TRAINING" "$TRAINING_SLEEP_SECONDS" "CUDA_VISIBLE_DEVICES=0 " "$TRAINING_ARGS" "training.log" "[TRAINING] work_dir=$MORPION_WORK_DIR\n[TRAINING] anemone_repo_root=$ANEMONE_REPO_ROOT\n[TRAINING] coral_repo_root=$CORAL_REPO_ROOT\n[TRAINING] atomheart_repo_root=$ATOMHEART_REPO_ROOT\n[TRAINING] training_export_mode=$TRAINING_EXPORT_MODE\n[TRAINING] evaluator_names=${MORPION_TRAINING_EVALUATOR_NAMES:-all}\n[TRAINING] max_rows=${MORPION_TRAINING_MAX_ROWS:-all}\n[TRAINING] row_chunk_size=$MORPION_TRAINING_ROW_CHUNK_SIZE\n[TRAINING] evaluator_diagnostics_max_rows=$MORPION_EVALUATOR_DIAGNOSTICS_MAX_ROWS\n[TRAINING] skip_evaluator_diagnostics=$MORPION_SKIP_EVALUATOR_DIAGNOSTICS\n[TRAINING] min_available_ram_mb=${MORPION_MIN_AVAILABLE_RAM_MB:-disabled}\n[TRAINING] rollout: enabled=$MORPION_ROLLOUT_AFTER_OPENING max_extra_steps=$MORPION_ROLLOUT_MAX_EXTRA_STEPS action_selector=$MORPION_ROLLOUT_ACTION_SELECTOR_KIND random_seed=$MORPION_ROLLOUT_RANDOM_SEED stop_on_existing_node=$MORPION_ROLLOUT_STOP_ON_EXISTING_NODE"
fi
if should_launch_worker reevaluation; then
  launch_worker_terminal "REEVALUATION" "$REEVALUATION_SLEEP_SECONDS" "CUDA_VISIBLE_DEVICES=1 " "$REEVALUATION_ARGS" "reevaluation.log" "[REEVALUATION] work_dir=$MORPION_WORK_DIR\n[REEVALUATION] anemone_repo_root=$ANEMONE_REPO_ROOT\n[REEVALUATION] coral_repo_root=$CORAL_REPO_ROOT\n[REEVALUATION] atomheart_repo_root=$ATOMHEART_REPO_ROOT\n[REEVALUATION] training_export_mode=$TRAINING_EXPORT_MODE\n[REEVALUATION] min_available_ram_mb=${MORPION_MIN_AVAILABLE_RAM_MB:-disabled}\n[REEVALUATION] rollout: enabled=$MORPION_ROLLOUT_AFTER_OPENING max_extra_steps=$MORPION_ROLLOUT_MAX_EXTRA_STEPS action_selector=$MORPION_ROLLOUT_ACTION_SELECTOR_KIND random_seed=$MORPION_ROLLOUT_RANDOM_SEED stop_on_existing_node=$MORPION_ROLLOUT_STOP_ON_EXISTING_NODE"
fi

if [[ "$MORPION_CLUSTER_HEADLESS" == "1" ]]; then
  echo "[CLUSTER] logs=$LOG_DIR active_limit=${MORPION_CLUSTER_MAX_SECONDS}s stop_grace=${MORPION_CLUSTER_STOP_GRACE_SECONDS}s"
  next_status=$SECONDS
  persistent_failure=0
  while (( SECONDS < CLUSTER_DEADLINE )); do
    if ! resource_monitor_running; then
      echo "[CLUSTER] resource monitor exited; stopping owned worker groups" >&2
      break
    fi
    alive=0
    for pid in "${CLUSTER_PIDS[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    persistent_group_exited=0
    for pid in "${PERSISTENT_PIDS[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then persistent_group_exited=1; fi
    done
    if [[ "$persistent_group_exited" == "1" ]]; then
      echo "[CLUSTER] persistent worker exited; stopping all owned groups before restart" >&2
      persistent_failure=1
      break
    fi
    for pid in "${CLUSTER_PIDS[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        if wait "$pid"; then
          : # Growth may finish its recorded budget while readers are still live.
        else
          echo "[CLUSTER] worker group failed; stopping all owned groups before restart" >&2
          CLUSTER_WORKER_FAILED=1
          break
        fi
      fi
    done
    if [[ "$CLUSTER_WORKER_FAILED" == "1" ]]; then break; fi
    if [[ "$alive" == "0" ]]; then break; fi
    if (( SECONDS >= next_status )); then
      echo "[CLUSTER] remaining_seconds=$((CLUSTER_DEADLINE - SECONDS)); worker logs in $LOG_DIR"
      next_status=$((SECONDS + 30))
    fi
    sleep 1
  done
  if (( SECONDS >= CLUSTER_DEADLINE )) && [[ "$persistent_failure" == "0" && "$CLUSTER_WORKER_FAILED" == "0" ]]; then
    # Do not authenticate a worker that exited before the shutdown request.
    for pid in "${PERSISTENT_PIDS[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then persistent_failure=1; fi
    done
    if [[ "$persistent_failure" == "0" ]]; then
      supervisor_shutdown_intent || persistent_failure=1
    fi
  fi
  stop_headless_workers
  echo "[CLUSTER] stopped; inspect run_state.json, pipeline/, and logs/ for final progress"
  if [[ "$CLUSTER_STOP_FAILED" == "1" ]]; then exit 124; fi
  if [[ "$persistent_failure" == "1" || "$CLUSTER_WORKER_FAILED" == "1" ]]; then exit 1; fi
elif [[ "$MORPION_CLUSTER_OPEN_STATUS" == "1" ]]; then
  launch_status_terminal
fi
