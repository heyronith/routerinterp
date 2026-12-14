#!/usr/bin/env python3
"""Independent T005-S1 monitor: capture app IDs early; cancel on deadline if needed."""
from __future__ import annotations
import json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

RUNTIME = Path(os.environ["ROUTERINTERP_S0_RUNTIME_DIR"])
FINAL = Path(os.environ["ROUTERINTERP_S0_FINAL_RECORDS_DIR"])
LOG = FINAL / "monitor.log"
STATE = FINAL / "monitor_state.json"
STOP = FINAL / "monitor_stop"

# Per-operation wall limits (seconds) from authorized specs / watchdog.
LIMITS = {
    "image_create": 780.0,      # 600 + 180
    "volume_create": 180.0,     # 120 + 60
    "checkpoint_download": 2520.0,  # 2400 + 120
    "l40s_smoke": 1200.0,       # 900 + 300
}

def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def app_info(app_id: str) -> dict:
    try:
        out = subprocess.check_output(["modal","app","info","--json", app_id], text=True, stderr=subprocess.STDOUT, timeout=60)
        return json.loads(out)
    except Exception as e:
        return {"error": str(e), "app_id": app_id}

def cancel(app_id: str) -> dict:
    log(f"CANCEL {app_id}")
    try:
        out = subprocess.check_output(["modal","app","stop","-y", app_id], text=True, stderr=subprocess.STDOUT, timeout=120)
        info = app_info(app_id)
        return {"stopped": True, "stdout": out[-500:], "info": info}
    except Exception as e:
        return {"stopped": False, "error": str(e), "info": app_info(app_id)}

def main() -> None:
    log("monitor_start")
    seen: dict[str, str] = {}
    started: dict[str, float] = {}
    state = {"seen_app_ids": seen, "cancellations": [], "events": []}
    while not STOP.exists():
        for path in sorted(RUNTIME.glob("t005s0_*_inflight.json")):
            data = load_json(path) or {}
            op = str(data.get("operation") or path.name)
            app_id = data.get("app_id")
            if op not in started:
                started[op] = time.time()
                log(f"inflight_seen op={op} app_id={app_id}")
            if isinstance(app_id, str) and app_id.startswith("ap-") and seen.get(op) != app_id:
                seen[op] = app_id
                log(f"app_id_captured op={op} app_id={app_id}")
                STATE.write_text(json.dumps(state, indent=2) + "\n")
                (FINAL / f"app_id_{op}.json").write_text(json.dumps({"operation": op, "app_id": app_id, "captured_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2)+"\n")
            # deadline check
            for key, limit in LIMITS.items():
                if key in started and key in seen:
                    elapsed = time.time() - started[key]
                    if elapsed > limit:
                        # Only cancel if still running
                        aid = seen[key]
                        info = app_info(aid)
                        state_name = str(((info.get("lifecycle") or {}).get("state") if isinstance(info, dict) else "") or info.get("state") or "")
                        if "stop" not in state_name.lower() and "dead" not in state_name.lower():
                            result = cancel(aid)
                            state["cancellations"].append({"operation": key, "app_id": aid, "elapsed": elapsed, "result": result})
                            STATE.write_text(json.dumps(state, indent=2, default=str) + "\n")
                            log(f"cancelled_over_limit op={key} elapsed={elapsed}")
                            started.pop(key, None)
        # also scan result/failure for termination evidence
        for path in sorted(list(FINAL.glob("t005s0_*_result.json")) + list(FINAL.glob("t005s0_*_failure.json"))):
            data = load_json(path) or {}
            app_id = data.get("app_id")
            if isinstance(app_id, str) and app_id.startswith("ap-"):
                evidence_path = FINAL / f"termination_{path.stem}.json"
                if not evidence_path.exists():
                    evidence_path.write_text(json.dumps({"source": path.name, "app_id": app_id, "info": app_info(app_id)}, indent=2, default=str)+"\n")
                    log(f"termination_evidence {path.name} {app_id}")
        STATE.write_text(json.dumps(state, indent=2, default=str) + "\n")
        time.sleep(5)
    log("monitor_stop")

if __name__ == "__main__":
    main()
