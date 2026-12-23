"""Phase 2: time-decay weights. Validation only. Resume-safe via trials.jsonl keys.
python -B ease_v2/phase2.py coarse | tune | foldb | summary
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R
from data import OUT, load_fold, read_films

HS = (7, 14, 30, 60, 120)
WMINS = (0.0, 0.1, 0.3)
WINS = (30, 60, 90)
CUT = {"A": "2021-08-05", "B": "2021-07-26"}


def setup(names=("A",)):
    frame = read_films()
    ctx = {}
    for n in names:
        fold = load_fold(n, frame)
        ctx[n] = {"fold": fold, "pairs": E.Pairs(frame, fold, CUT[n]),
                  "mean_bin": float(fold.train.item_counts.mean())}
    return ctx


def cohorts_of(n):
    return ("val3k", "val_full") if n == "A" else ("full",)


def all_done(spec, n):
    d = R.done_set()
    return all(R.spec_key({**spec, "fold": n, "cohort": c}) in d for c in cohorts_of(n))


def spec_of(mode, h, wmin, win, lam):
    return {"phase": "phase2", "mode": mode, "h": h, "wmin": wmin, "win": win, "lam": round(float(lam), 3)}


def base_W(c, n):
    """Binary EASE lambda=2000 weights for fold n (cached file)."""
    fold = c["fold"]
    gram = R.GramCache(fold, "bin", fold.matrix)
    wpath, info = R.fit_weights(fold, gram, np.full(fold.matrix.shape[1], R.BASE_LAMBDA), tag="Wbase")
    return wpath


def run_fit(c, n, h, wmin, win, lam_scale=1.0, lam_abs=None, modes=("a", "c")):
    """Fit one training-weight config; score modes a (binary hist) and c (weighted hist)."""
    fold, pairs = c["fold"], c["pairs"]
    w = E.decay_weights(pairs.age, h, wmin)
    keep = None if win is None else (pairs.age < win)
    X = pairs.matrix(w, keep)
    key = f"h{h}_w{wmin}_n{win}"
    gram = R.GramCache(fold, key, X)
    md = gram.ensure()
    lam = lam_abs if lam_abs is not None else R.BASE_LAMBDA * md / c["mean_bin"] * lam_scale
    specs = {m: spec_of(m, h, wmin, win, lam) for m in modes}
    todo = [m for m in modes if not all_done(specs[m], n)]
    if todo:
        wpath, info = R.fit_weights(fold, gram, np.full(X.shape[1], lam), tag=f"W2")
        hw = pairs.matrix(w)  # weighted history
        for m in todo:
            hist = fold.matrix if m == "a" else hw
            R.run_eval_log(specs[m], fold, hist, wpath, cohorts_of(n), info, extra={'mean_diag': md, 'lam_rel': lam / md})
            print(f"  {n} {specs[m]}", flush=True)
    gram.drop()
    return lam


def coarse():
    c = setup(("A",))["A"]
    n = "A"
    # mode b: base weights, history weighted
    base_specs = {(h, wm): spec_of("b", h, wm, None, R.BASE_LAMBDA) for h in HS for wm in WMINS}
    if not all(all_done(s, n) for s in base_specs.values()):
        wpath = base_W(c, n)
        for (h, wm), s in base_specs.items():
            if all_done(s, n):
                continue
            hw = c["pairs"].matrix(E.decay_weights(c["pairs"].age, h, wm))
            R.run_eval_log(s, c["fold"], hw, wpath, cohorts_of(n))
            print(f"  {n} {s}", flush=True)
    for h in HS:
        for wm in WMINS:
            run_fit(c, n, h, wm, None)
    for win in WINS:
        run_fit(c, n, None, 0.0, win, modes=("a",))
    print("coarse done", flush=True)


def ext():
    """Optimum was at the grid edge (h=7): extend with shorter half-lives (logged as extension)."""
    c = setup(("A",))["A"]
    for h in (3, 5, 2, 4):
        for wm in (0.0, 0.05, 0.1):
            run_fit(c, "A", h, wm, None)
    print("ext done", flush=True)


def load_trials(n="A", cohort="val_full"):
    rows = [r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase2" and r["fold"] == n and r["cohort"] == cohort]
    return rows


def key_cfg(r):
    s = r["spec"]
    return (s["mode"], s["h"], s["wmin"], s["win"])


def tune():
    rows = load_trials()
    best = {}
    for r in rows:
        k = key_cfg(r)
        if k not in best or r["ndcg_at_10"] > best[k]["ndcg_at_10"]:
            best[k] = r
    ranked = sorted(best.values(), key=lambda r: -r["ndcg_at_10"])
    print("top coarse:", [(key_cfg(r), round(r["ndcg_at_10"], 6)) for r in ranked[:8]], flush=True)
    c = setup(("A",))["A"]
    for r in ranked[:5]:
        mode, h, wm, win = key_cfg(r)
        lam0 = r["spec"]["lam"]
        if mode == "b":
            continue  # lambda unchanged for history-only
        for scale in (0.5, 2.0):
            run_fit(c, "A", h, wm, win, lam_abs=round(lam0 * scale, 3), modes=(mode,))
    print("tune done", flush=True)


def best_configs(n="A", top=5):
    rows = load_trials(n, "val_full" if n == "A" else "full")
    best = {}
    for r in rows:
        k = key_cfg(r)
        if k not in best or r["ndcg_at_10"] > best[k]["ndcg_at_10"]:
            best[k] = r
    return sorted(best.values(), key=lambda r: -r["ndcg_at_10"])[:top]


def foldb():
    top = best_configs("A", 5)
    ctx = setup(("B",))["B"]
    for r in top:
        mode, h, wm, win = key_cfg(r)
        if mode == "b":
            spec = spec_of("b", h, wm, None, R.BASE_LAMBDA)
            if not all_done(spec, "B"):
                wpath = base_W(ctx, "B")
                hw = ctx["pairs"].matrix(E.decay_weights(ctx["pairs"].age, h, wm))
                R.run_eval_log(spec, ctx["fold"], hw, wpath, cohorts_of("B"))
                print(f"  B {spec}", flush=True)
        else:
            run_fit_rel(ctx, h, wm, win, r, mode)
    print("foldb done", flush=True)


def run_fit_rel(ctx, h, wm, win, rec, mode):
    """Fold-B fit using the lambda ratio (lambda / Gram mean diagonal) chosen on fold A."""
    fold, pairs = ctx["fold"], ctx["pairs"]
    lam_rel = rec["lam_rel"]
    w = E.decay_weights(pairs.age, h, wm)
    keep = None if win is None else (pairs.age < win)
    X = pairs.matrix(w, keep)
    gram = R.GramCache(fold, f"h{h}_w{wm}_n{win}", X)
    md = gram.ensure()
    lam = round(lam_rel * md, 3)
    spec = spec_of(mode, h, wm, win, lam)
    if not all_done(spec, "B"):
        wpath, info = R.fit_weights(fold, gram, np.full(X.shape[1], lam), tag="W2")
        hist = fold.matrix if mode == "a" else pairs.matrix(w)
        R.run_eval_log(spec, fold, hist, wpath, cohorts_of("B"), info)
        print(f"  B {spec}", flush=True)
    gram.drop()


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        {"ext": ext, "coarse": coarse, "tune": tune, "foldb": foldb}[sys.argv[1]]()
