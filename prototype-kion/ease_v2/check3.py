import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threadpoolctl import threadpool_limits
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films
rows = core.read_jsonl(R.TRIALS)
base_a = next(r for r in rows if r["phase"]=="phase4" and r["fold"]=="A" and r["cohort"]=="val_full" and r["spec"]["name"]=="alpha" and r["spec"]["alpha"]==0.0 and r["spec"]["lam"]==300.0)
b0 = next(r for r in rows if r["phase"]=="phase5" and r["fold"]=="B" and r["spec"]["delta"]==0)
v1 = json.load(open(OUT/"current_best_v1_pre_alpha.json"))["base"]
with threadpool_limits(4, user_api="blas"):
    frame = read_films(); fold = load_fold("B", frame); pairs = E.Pairs(frame, fold, "2021-07-26")
    for name in ("logdur", "lin_0.5"):
        a = next(r for r in rows if r["phase"]=="phase3" and r["fold"]=="A" and r["cohort"]=="val_full" and r["spec"]["name"]==name and r["spec"]["use"]=="hist")
        print(name, "A", a["ndcg_at_10"], E.paired_ci(R.load_peruser(a), R.load_peruser(base_a)), flush=True)
        base = dict(v1, pct=name, pct_use="hist")
        mat = PL.materialize({"base": base, "future": None}, fold, pairs, "c3", lam_mode="rel")
        s = {"phase": "phase3", "name": name, "use": "hist", "base": v1}
        rec = R.run_eval_log(s, fold, mat["H"], mat["w"], ("full",))[0]
        print(name, "B", rec["ndcg_at_10"], b0["ndcg_at_10"], E.paired_ci(R.load_peruser(rec), R.load_peruser(b0)), flush=True)
