"""Phase 7a: re-assemble on the alpha=0.75 base: lambda (3 values) x {binary hist, pct-linear-0.5 weighted hist}; then re-tune the
future-target mix. Fold A val_full; CI vs the base and fold-B check are done by phase7b."""
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threadpoolctl import threadpool_limits
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films

cur = json.load(open(OUT / "current_best.json"))
base0 = cur["base"]
done = R.done_set()
with threadpool_limits(4, user_api="blas"):
    frame = read_films(); fold = load_fold("A", frame); pairs = E.Pairs(frame, fold, "2021-08-05")
    cohorts = ("val3k", "val_full")
    for lam in (75.0, 150.0, 300.0):
        for pct in (None, "lin_0.5"):
            base = dict(base0, lam_abs=lam, pct=pct, pct_use="hist")
            s = {"phase": "phase7a", "step": "lam_pct", "lam": lam, "pct": pct}
            if R.spec_key({**s, "fold": "A", "cohort": "val_full"}) in done:
                continue
            mat = PL.materialize({"base": base, "future": None}, fold, pairs, "p7a", lam_mode="abs")
            R.run_eval_log(s, fold, mat["H"], mat["w"], cohorts)
            print(s, flush=True)
rows = [r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase7a" and r["cohort"] == "val_full"]
for r in sorted(rows, key=lambda r: -r["ndcg_at_10"]): print(r["spec"]["lam"], r["spec"]["pct"], round(r["ndcg_at_10"], 6))
