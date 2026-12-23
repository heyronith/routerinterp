#!/bin/zsh
# Detach the remaining IPR-03 campaign from the launching session.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STATE_DIR="${1:-execution_records/ipr_03_integration/production/campaign}"
LOG="${2:-execution_records/ipr_03_integration/production/campaign_launch.log}"
PID_FILE="${3:-execution_records/ipr_03_integration/production/campaign.pid}"
PYTHON="${ROUTERINTERP_PYTHON:-/Users/ronny/Desktop/Research/AI Alignment Projects_Claude/routerinterp/.venv/bin/python}"
mkdir -p "$(dirname "$LOG")" "$(dirname "$PID_FILE")" "$STATE_DIR"
export PYTHONPATH=src:.
export PYTHONUNBUFFERED=1
export IPR03_R4_PAID_EXECUTE=1
export IPR03_R4_GPU_ENGINEERING_EXECUTE=1
export ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE=1
# Portable daemonize: macOS has no setsid(1). Double-fork + setsid(2) survives
# local shell or agent-session interruption.
"$PYTHON" - "$PYTHON" "$ROOT" "$STATE_DIR" "$LOG" "$PID_FILE" <<'PY'
import os
import sys

python, root, state_dir, log, pid_file = sys.argv[1:6]
if os.fork() > 0:
    raise SystemExit(0)
os.setsid()
if os.fork() > 0:
    raise SystemExit(0)
os.chdir(root)
os.umask(0)
devnull = os.open(os.devnull, os.O_RDWR)
os.dup2(devnull, 0)
log_fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
os.dup2(log_fd, 1)
os.dup2(log_fd, 2)
os.environ["PYTHONPATH"] = "src:."
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["IPR03_R4_PAID_EXECUTE"] = "1"
os.environ["IPR03_R4_GPU_ENGINEERING_EXECUTE"] = "1"
os.environ["ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE"] = "1"
os.execv(
    python,
    [
        python,
        "-u",
        "-m",
        "routerinterp.representations.ipr03_integration",
        "--state-dir",
        state_dir,
        "--pid-file",
        pid_file,
    ],
)
PY
# The daemon writes its own pid after exec. Wait briefly for that file.
for _ in {1..50}; do
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "started pid=$(cat "$PID_FILE") log=$LOG"
    exit 0
  fi
  sleep 0.1
done
echo "campaign launcher did not become ready" >&2
exit 1
