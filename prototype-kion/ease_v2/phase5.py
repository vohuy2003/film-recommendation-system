"""Phase 5: ridge regression 'past -> future' (EASE learns to predict the last-delta days), mixed with the best EASE.
python -B ease_v2/phase5.py A | B   (B = fold-B check of the fold-A winner)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films

CUT = {"A": "2021-08-05", "B": "2021-07-26"}
DELTAS = (7, 14, 30)
LAM_RELS = (2.0, 7.0, 20.0)
MIXES = (1.0, 0.75, 0.5, 0.25)


ridge_weights = PL.ridge_weights


def load_base():
    return json.loads((OUT / "phase2_best.json").read_text(encoding="utf-8"))


def base_weights(fold, pairs, base, tag):
    """Fit the current best EASE (phase-2 winner) -> (W path, H matrix, lam_rel info)."""
    X, H = PL.build_XH(pairs, base)
    gram = R.GramCache(fold, "p5base", X)
    md = gram.ensure()
    lam = round(base["lam_rel"] * md, 3)
    wpath, info = R.fit_weights(fold, gram, np.full(X.shape[1], lam), tag=tag)
    gram.drop()
    return wpath, H, lam


def run(name):
    frame = read_films()
    fold = load_fold(name, frame)
    pairs = E.Pairs(frame, fold, CUT[name])
    base = load_base()
    cohorts = ("val3k", "val_full") if name == "A" else ("full",)
    wc = "val_full" if name == "A" else "full"
    done = R.done_set()
    w_e, H, lam_e = base_weights(fold, pairs, base, f"W5e")
    users = np.arange(0, len(fold.train.user_ids), 40)  # same scale sample as pipeline.materialize
    s_e = E.score_scale(w_e, fold, H, users)
    spec0 = {"phase": "phase5", "base": base, "delta": 0, "lam_rel": 0, "mix": 0.0}
    if R.spec_key({**spec0, "fold": name, "cohort": wc}) not in done:
        R.run_eval_log(spec0, fold, H, w_e, cohorts)
    deltas = DELTAS if name == "A" else [json.loads((OUT / "phase5_best.json").read_text())["delta"]]
    lams = LAM_RELS if name == "A" else [json.loads((OUT / "phase5_best.json").read_text())["lam_rel"]]
    mixes = MIXES if name == "A" else [json.loads((OUT / "phase5_best.json").read_text())["mix"]]
    for delta in deltas:
        Xp = pairs.matrix(None, pairs.age >= delta)
        Xf = pairs.matrix(None, pairs.age < delta)
        M = (Xp.T @ Xf).tocsr()
        gram = R.GramCache(fold, f"p5d{delta}", Xp)
        md = gram.ensure()
        for lam_rel in lams:
            specs = {a: {"phase": "phase5", "base": base, "delta": delta, "lam_rel": lam_rel, "mix": a} for a in mixes}
            if all(R.spec_key({**s, "fold": name, "cohort": wc}) in done for s in specs.values()):
                continue
            lam = lam_rel * md
            gram.ensure()
            E.fit_P(gram.path, E.CACHE / f"P5_{name}.npy", Xp, np.full(Xp.shape[1], lam))
            ridge_weights(E.CACHE / f"P5_{name}.npy", M, E.CACHE / f"W5f_{name}.npy")
            s_f = E.score_scale(E.CACHE / f"W5f_{name}.npy", fold, H, users)
            for a, s in specs.items():
                if R.spec_key({**s, "fold": name, "cohort": wc}) in done:
                    continue
                parts = [(E.CACHE / f"W5f_{name}.npy", a / s_f)] + ([(w_e, (1 - a) / s_e)] if a < 1 else [])
                E.blend_weights(parts, E.CACHE / f"W5m_{name}.npy")
                R.run_eval_log(s, fold, H, E.CACHE / f"W5m_{name}.npy", cohorts, extra={"s_e": s_e, "s_f": s_f, "lam_abs": lam})
                print(f"  {name} delta={delta} lam_rel={lam_rel} mix={a}", flush=True)
        gram.drop()
    print(f"phase5 {name} done", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        run(sys.argv[1])
