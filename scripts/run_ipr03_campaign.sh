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
# New session: survives local shell or agent-session interruption.
nohup setsid "$PYTHON" -u -m routerinterp.representations.ipr03_integration \
  --state-dir "$STATE_DIR" \
  --pid-file "$PID_FILE" \
  >>"$LOG" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "started pid=$(cat "$PID_FILE") log=$LOG"
