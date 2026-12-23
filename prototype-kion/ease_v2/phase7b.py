"""Phase 7b: future-target mix re-tuned on the new base (alpha 0.75 + pct-weighted history). Fold A or B (B: one config)."""
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threadpoolctl import threadpool_limits
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films

CUT = {"A": "2021-08-05", "B": "2021-07-26"}
name = sys.argv[1]
cur = json.load(open(OUT / "current_best.json"))
base = cur["base"]
cohorts = ("val3k", "val_full") if name == "A" else ("full",)
wc = cohorts[-1]
if name == "A":
    grid_l, grid_m = (7.0, 20.0, 40.0), (0.15, 0.25, 0.35, 0.5)
else:
    ch = json.load(open(OUT / "phase7b_best.json")); grid_l, grid_m = (ch["lam_rel"],), (ch["mix"],)
done = R.done_set()
mode = "abs" if name == "A" else "rel"
with threadpool_limits(4, user_api="blas"):
    frame = read_films(); fold = load_fold(name, frame); pairs = E.Pairs(frame, fold, CUT[name])
    m0 = PL.materialize({"base": base, "future": None}, fold, pairs, "p7b", lam_mode=mode)
    w_e, H = m0["w"], m0["H"]
    s0 = {"phase": "phase7b", "lam_rel": 0, "mix": 0.0}
    if R.spec_key({**s0, "fold": name, "cohort": wc}) not in done:
        R.run_eval_log(s0, fold, H, w_e, cohorts)
    users = np.arange(0, len(fold.train.user_ids), 40)
    s_e = E.score_scale(w_e, fold, H, users)
    Xp = pairs.matrix(None, pairs.age >= 7); Xf = pairs.matrix(None, pairs.age < 7)
    M = (Xp.T @ Xf).tocsr()
    gram = R.GramCache(fold, "p7b", Xp); md = gram.ensure()
    for lam_rel in grid_l:
        specs = {a: {"phase": "phase7b", "lam_rel": lam_rel, "mix": a} for a in grid_m}
        if all(R.spec_key({**s, "fold": name, "cohort": wc}) in done for s in specs.values()):
            continue
        lam = lam_rel * md
        p_path = E.CACHE / f"P7b_{name}.npy"
        E.fit_P(gram.path, p_path, Xp, np.full(Xp.shape[1], lam))
        w_f = E.CACHE / f"W7bf_{name}.npy"
        PL.ridge_weights(p_path, M, w_f)
        s_f = E.score_scale(w_f, fold, H, users)
        for a, s in specs.items():
            if R.spec_key({**s, "fold": name, "cohort": wc}) in done:
                continue
            E.blend_weights([(w_f, a / s_f), (w_e, (1 - a) / s_e)], E.CACHE / f"W7bm_{name}.npy")
            R.run_eval_log(s, fold, H, E.CACHE / f"W7bm_{name}.npy", cohorts, extra={"lam_abs": lam})
            print(name, s, flush=True)
    gram.drop()
rows = [r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase7b" and r["fold"] == name and r["cohort"] == wc]
for r in sorted(rows, key=lambda r: -r["ndcg_at_10"])[:6]:
    print(r["spec"]["lam_rel"], r["spec"]["mix"], round(r["ndcg_at_10"], 6), r.get("lam_abs"))
