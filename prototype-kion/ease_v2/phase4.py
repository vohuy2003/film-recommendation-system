"""Phase 4: popularity-aware regularisation / DLAE / EDLAE-style diagonal relaxation, user normalisation, rare-item filter,
popularity de-biasing at scoring. Evaluated on the EASE component alone (phase-2 winner) with the common scorer.
Paper facts (Steck 2020, NeurIPS, Eq.3-9): DLAE B = I - P*Lambda with Lambda = p/q diag(X'X); full-rank EDLAE (full emphasis)
B = I - P dMat(1/diag P) with the same P  => EASE with lambda_i = (p/q) G_ii.  The xi-relaxation below (gamma_j = max(lambda_j,
(1-xi)/P_jj), i.e. diag(B) <= xi) is our own KKT-style extension, not from the paper.
python -B ease_v2/phase4.py A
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
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
XIS = (0.05, 0.1, 0.2)
BETAS = (0.1, 0.2, 0.3)
GS = (0.25, 0.5)
MS = (2, 3, 5)


def spec_of(name, **kw):
    return {"phase": "phase4", "name": name, **{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in kw.items()}}


def run(fold_name="A", only=None):
    frame = read_films()
    fold = load_fold(fold_name, frame)
    pairs = E.Pairs(frame, fold, CUT[fold_name])
    cur = json.loads((OUT / "current_best.json").read_text(encoding="utf-8"))
    base = cur["base"]
    cohorts = ("val3k", "val_full") if fold_name == "A" else ("full",)
    wc = cohorts[-1]
    X, H = PL.build_XH(pairs, base)
    lam0 = base["lam_abs"]
    n = X.shape[1]
    done = R.done_set()

    def todo(s):
        return R.spec_key({**s, "fold": fold_name, "cohort": wc}) not in done

    gram = R.GramCache(fold, "p4base", X)
    gram.ensure()
    gdiag = np.asarray(np.load(gram.path, mmap_mode="r").diagonal(), dtype=np.float64)
    mean_g = gdiag.mean()
    pop = fold.train.item_counts

    def lam_vec(lam, alpha):
        return lam * (np.maximum(gdiag, 1e-9) / mean_g) ** alpha

    # ---- alpha x lambda (xi=0 -> EASE with popularity-scaled ridge; alpha=1 ~ DLAE/EDLAE ridge)
    results = {}
    for alpha in ALPHAS:
        for lam in (lam0 / 2, lam0, lam0 * 2):
            s = spec_of("alpha", alpha=alpha, lam=lam0 * 1.0 if lam == lam0 else lam)
            if not todo(s):
                continue
            lv = lam_vec(lam, alpha)
            wpath, info = R.fit_weights(fold, gram, lv, tag="W4")
            R.run_eval_log(s, fold, H, wpath, cohorts, info)
            print("  ", s, flush=True)
    rows = [r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase4" and r["fold"] == fold_name and r["cohort"] == wc and r["spec"]["name"] == "alpha"]
    best = max(rows, key=lambda r: (r["ndcg_at_10"], -r["spec"]["lam"]))
    a_b, l_b = best["spec"]["alpha"], best["spec"]["lam"]
    print("best alpha/lam:", a_b, l_b, best["ndcg_at_10"], flush=True)
    # ---- xi relaxation at best alpha/lambda
    lv = lam_vec(l_b, a_b)
    for xi in XIS:
        s = spec_of("xi", alpha=a_b, lam=l_b, xi=xi)
        if todo(s):
            wpath, info = R.fit_weights(fold, gram, lv, tag="W4", gamma=lambda d, xi=xi, lv=lv: np.maximum(lv, (1 - xi) / d))
            R.run_eval_log(s, fold, H, wpath, cohorts, info)
            print("  ", s, flush=True)
    # ---- popularity de-bias at scoring (re-fit the best alpha/lambda once)
    sb = [spec_of("beta", alpha=a_b, lam=l_b, beta=b) for b in BETAS]
    if any(todo(s) for s in sb):
        wpath, info = R.fit_weights(fold, gram, lv, tag="W4")
        for b, s in zip(BETAS, sb):
            if todo(s):
                R.run_eval_log(s, fold, H, wpath, cohorts, info, col_scale=E.popularity_pow(pop, b))
                print("  ", s, flush=True)
    gram.drop()
    # ---- user normalisation 1/|u|^g and rare-item filter m (new Grams)
    ulen = np.asarray(X.getnnz(axis=1), dtype=np.float64)
    for g in GS:
        s = spec_of("g", alpha=a_b, lam=l_b, g=g)
        if not todo(s):
            continue
        Xg = X.multiply(1.0 / np.maximum(ulen, 1)[:, None] ** g).tocsr().astype(np.float32)
        gr = R.GramCache(fold, f"p4g{g}", Xg)
        gr.ensure()
        gd = np.asarray(np.load(gr.path, mmap_mode="r").diagonal(), dtype=np.float64)
        lam_rel = l_b / mean_g
        lvg = lam_rel * gd.mean() * (np.maximum(gd, 1e-9) / gd.mean()) ** a_b
        wpath, info = R.fit_weights(fold, gr, lvg, tag="W4")
        R.run_eval_log(s, fold, H, wpath, cohorts, info, extra={"lam_rel_scaled": lam_rel})
        print("  ", s, flush=True)
        gr.drop()
    for m in MS:
        s = spec_of("m", alpha=a_b, lam=l_b, m=m)
        if not todo(s):
            continue
        keep_item = pop >= m
        Xm = (X @ __import__("scipy.sparse", fromlist=["diags"]).diags(keep_item.astype(np.float32))).tocsr()
        gr = R.GramCache(fold, f"p4m{m}", Xm)
        gr.ensure()
        wpath, info = R.fit_weights(fold, gr, lv, tag="W4")
        R.run_eval_log(s, fold, H, wpath, cohorts, info, extra={"items_kept": int(keep_item.sum())})
        print("  ", s, flush=True)
        gr.drop()
    print(f"phase4 {fold_name} done", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        run(sys.argv[1])
