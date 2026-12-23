import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threadpoolctl import threadpool_limits
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films
rows = core.read_jsonl(R.TRIALS)
a1 = next(r for r in rows if r["phase"]=="phase4" and r["fold"]=="A" and r["cohort"]=="val_full" and r["spec"]["name"]=="alpha" and r["spec"]["alpha"]==0.75 and r["spec"]["lam"]==150.0)
a0 = next(r for r in rows if r["phase"]=="phase4" and r["fold"]=="A" and r["cohort"]=="val_full" and r["spec"]["name"]=="alpha" and r["spec"]["alpha"]==0.0 and r["spec"]["lam"]==300.0)
print("A", a1["ndcg_at_10"], a0["ndcg_at_10"], E.paired_ci(R.load_peruser(a1), R.load_peruser(a0)))
cur = json.load(open(OUT/"current_best.json"))
base = dict(cur["base"]); md_a = base["lam_abs"]/base["lam_rel"]
base.update(alpha=0.75, lam_abs=150.0, lam_rel=150.0/md_a)
spec = {"base": base, "future": None}
with threadpool_limits(4, user_api="blas"):
    frame = read_films(); fold = load_fold("B", frame); pairs = E.Pairs(frame, fold, "2021-07-26")
    mat = PL.materialize(spec, fold, pairs, "c4", lam_mode="rel")
    s = {"phase": "phase4", "name": "alpha_B", "alpha": 0.75, "lam_rel": base["lam_rel"]}
    rec = R.run_eval_log(s, fold, mat["H"], mat["w"], ("full",))[0]
b0 = next(r for r in rows if r["phase"]=="phase5" and r["fold"]=="B" and r["spec"]["delta"]==0)
print("B", rec["ndcg_at_10"], b0["ndcg_at_10"], E.paired_ci(R.load_peruser(rec), R.load_peruser(b0)))
