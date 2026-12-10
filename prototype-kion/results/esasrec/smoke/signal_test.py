"""Exercise the real interrupt path of esasrec.py train (Ctrl+Break = same handler as Ctrl+C) and --stop-at."""
import datetime as dt
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\KING\IT\2026.1\Graduation Research 2")
PY = str(ROOT / ".venv-rectools" / "Scripts" / "python.exe")
SMOKE = ROOT / "prototype-kion" / "results" / "esasrec" / "smoke"
results = {}


def launch(out, *extra):
    log = open(SMOKE / f"{out}.log", "a", encoding="utf-8")
    cmd = [PY, "-B", "prototype-kion/esasrec.py", "train", "--out", f"prototype-kion/results/esasrec/smoke/{out}",
           "--max-steps-per-epoch", "150", *extra]
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)


def wait_training(out, timeout=180):
    """Wait until the step bar of epoch (current+1) is running (log contains 'ep ')."""
    log = SMOKE / f"{out}.log"
    start = time.time()
    while time.time() - start < timeout:
        if log.exists() and " ep " in log.read_text(encoding="utf-8", errors="ignore"):
            return
        time.sleep(1)
    raise TimeoutError(out)


def state(out):
    return json.loads((SMOKE / out / "state.json").read_text(encoding="utf-8"))


# 1) single interrupt during epoch 1 -> epoch 1 finishes, saved, clean exit; rerun resumes and completes.
p = launch("ctrlc_test", "--epochs", "3")
wait_training("ctrlc_test")
time.sleep(3)
t0 = time.time()
p.send_signal(signal.CTRL_BREAK_EVENT)
code = p.wait(300)
s = state("ctrlc_test")
results["single_interrupt"] = {"exit_code": code, "status": s["status"], "epoch_saved": s["epoch"],
                               "stop_reason": s.get("stop_reason"), "seconds_to_exit": round(time.time() - t0, 1)}
p = launch("ctrlc_test", "--epochs", "3")
code = p.wait(600)
s = state("ctrlc_test")
results["resume_after_interrupt"] = {"exit_code": code, "status": s["status"], "epoch": s["epoch"],
                                     "resumed_from": s["resumed_from"]}

# 2) double interrupt -> immediate exit (130), nothing new saved.
p = launch("ctrlc_double", "--epochs", "3")
wait_training("ctrlc_double")
time.sleep(3)
t0 = time.time()
p.send_signal(signal.CTRL_BREAK_EVENT)
time.sleep(1)
p.send_signal(signal.CTRL_BREAK_EVENT)
code = p.wait(120)
results["double_interrupt"] = {"exit_code": code, "seconds_to_exit": round(time.time() - t0, 1),
                               "last_pt_exists": (SMOKE / "ctrlc_double" / "last.pt").exists()}

# 3) --stop-at two minutes ahead: should stop at an epoch boundary before the deadline.
target = (dt.datetime.now() + dt.timedelta(minutes=2)).replace(second=0, microsecond=0)
p = launch("stopat_test", "--epochs", "100", "--stop-at", target.strftime("%H:%M"))
code = p.wait(600)
s = state("stopat_test")
results["stop_at"] = {"deadline": target.isoformat(), "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
                      "exit_code": code, "status": s["status"], "epochs_done": s["epoch"],
                      "stop_reason": s.get("stop_reason")}
(SMOKE / "signal_test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
