#!/bin/bash
# Waits for the EASE export flag, then tunes on val with the real EASE, locks, and runs the one-shot test.
cd "$(dirname "$0")/.." || exit 1
PY=../.venv-coldstart/Scripts/python.exe
FLAG=results/ease_v2/export/ALL_DONE.flag
LOG=results/ensemble/logs
echo "$(date) waiting for $FLAG" > $LOG/phaseB.status
for i in $(seq 1 720); do
  [ -f "$FLAG" ] && break
  sleep 120
done
if [ ! -f "$FLAG" ]; then echo "$(date) TIMEOUT no flag" > $LOG/phaseB.status; exit 2; fi
echo "$(date) flag found; tuning" > $LOG/phaseB.status
$PY ensemble/ens.py tune --ease final --tag B > $LOG/tuneB.log 2>&1 || { echo "$(date) tune FAILED" > $LOG/phaseB.status; exit 3; }
echo "$(date) tuned; running test once" > $LOG/phaseB.status
$PY ensemble/ens.py test --tag B > $LOG/testB.log 2>&1 || { echo "$(date) test FAILED" > $LOG/phaseB.status; exit 4; }
echo "$(date) ALL DONE" > $LOG/phaseB.status
