#!/bin/bash
# Tonight's run: preflight -> tune on val (locks the config) -> ONE-SHOT test. Start only on the user's word.
cd "$(dirname "$0")/.." || exit 1
PY=../.venv-coldstart/Scripts/python.exe
LOG=results/ensemble/logs
status() { echo "$(date '+%F %T') $*" | tee -a $LOG/night.status; }
step() {   # step <name> <args...>; one retry, then report the real cause
  local name=$1; shift
  for try in 1 2; do
    status "$name: start (try $try)"
    if $PY ensemble/ens.py "$@" > $LOG/night_$name.log 2>&1; then status "$name: OK"; return 0; fi
    status "$name: FAILED: $(tail -n 3 $LOG/night_$name.log | tr '\n' ' ')"
    sleep 30
  done
  return 1
}
step check check || exit 2
step tune tune --ease final --tag B || exit 3
step test test --tag B || exit 4
status "ALL DONE"
