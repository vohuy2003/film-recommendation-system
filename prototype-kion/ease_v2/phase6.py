"""Phase 6: blend user-normalised EASE scores with item 'hotness'. Sweep on val15k (fixed 15,000 val users, seed 42).
python -B ease_v2/phase6.py sweep | full | foldb
"""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films
from mult_vae_trainval import DISCOUNTS

CUT = {"A": "2021-08-05", "B": "2021-07-26"}
WINDOWS = (3, 7, 14, 30)
FUNCS = ("log1p", "sqrt", "rank")
NORMS = ("max", "z", "rank")
WGRID = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
GROUPS = ((0, 5), (6, 10), (11, 10**9))


def val15k_rows(fold):
    rows = fold.cohorts["val_full"].user_rows
    pick = np.sort(np.random.default_rng(42).choice(len(rows), 15000, replace=False))
    return pick  # positions inside the val_full cohort


def hot_feature(pairs, window, func):
    counts = np.bincount(pairs.fold.train.item_rows[pairs.age < window], minlength=pairs.n_items).astype(np.float64)
    if func == "log1p":
        v = np.log1p(counts)
    elif func == "sqrt":
        v = np.sqrt(counts)
    else:
        order = np.argsort(np.argsort(counts, kind="stable"), kind="stable")
        return (order / (len(counts) - 1)).astype(np.float32)
    return (v / v.max()).astype(np.float32)


def normalise(S, kind):
    """Per-user normalisation over unseen items (seen = -inf stay -inf)."""
    fin = np.isfinite(S)
    if kind == "max":
        m = np.where(fin, S, -np.inf).max(axis=1, keepdims=True)
        return S / np.maximum(m, 1e-12)
    if kind == "z":
        cnt = fin.sum(axis=1, keepdims=True)
        x = np.where(fin, S, 0.0)
        mean = x.sum(axis=1, keepdims=True) / cnt
        var = (np.where(fin, S - mean, 0.0) ** 2).sum(axis=1, keepdims=True) / cnt
        return (S - mean) / np.sqrt(var + 1e-12)
    order = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable").astype(np.float32)
    n_seen = (~fin).sum(axis=1, keepdims=True)
    out = (order - n_seen) / (S.shape[1] - n_seen)
    out[~fin] = -np.inf
    return out


def label_dense(fold, cohort, positions, n_items):
    train = fold.train
    lab = np.zeros((len(positions), n_items), dtype=bool)
    for i, p in enumerate(positions):
        ids = list(cohort.labels[p])
        lab[i, np.searchsorted(train.item_ids, ids)] = True
    return lab


def ndcg_from(chosen, lab):
    hits = np.take_along_axis(lab, chosen, axis=1)
    ideal = np.r_[0, DISCOUNTS.cumsum()][np.minimum(lab.sum(axis=1), 10)]
    return (hits @ DISCOUNTS) / np.maximum(ideal, 1e-12), lab.sum(axis=1)


def hist_len(fold, rows):
    return np.diff(fold.matrix.indptr)[rows]


def sweep(spec_path=OUT / "current_best.json"):
    frame = read_films()
    fold = load_fold("A", frame)
    pairs = E.Pairs(frame, fold, CUT["A"])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    mat = PL.materialize(spec, fold, pairs, "p6", lam_mode="abs")
    coh = fold.cohorts["val_full"]
    pos = val15k_rows(fold)
    rows = coh.user_rows[pos]
    rank, by_rank = core.tie_ranks(fold.train.item_counts)
    n_items = len(fold.train.item_ids)
    feats = {(w, f): hot_feature(pairs, w, f) for w in WINDOWS for f in FUNCS}
    combos = [(w, f, nm, wt) for w in WINDOWS for f in FUNCS for nm in NORMS for wt in WGRID if wt > 0]
    base_combo = [(None, None, nm, 0.0) for nm in NORMS]
    allc = base_combo + combos
    nd = {c: np.zeros(len(rows)) for c in allc}
    npos = np.zeros(len(rows))
    CH = 1500
    for start, S in tqdm(E.dense_chunks(mat["w"], fold, mat["H"], rows, chunk=CH), total=-(-len(rows) // CH), desc="val15k chunks"):
        sl = slice(start, start + len(S))
        lab = label_dense(fold, coh, pos[sl], n_items)
        for nm in NORMS:
            Sn = normalise(S, nm)
            fin = np.isfinite(Sn)
            for c in [c for c in allc if c[2] == nm]:
                if c[0] is None:
                    T = Sn
                else:
                    T = Sn + c[3] * feats[(c[0], c[1])][None, :]
                    T[~fin] = -np.inf
                chosen = core.topk_exact(T, rank, K10)
                nd[c][sl], npos[sl] = ndcg_from(chosen, lab)
    lens = hist_len(fold, rows)
    res = []
    for c in allc:
        r = {"window": c[0], "func": c[1], "norm": c[2], "w": c[3], "ndcg_val15k": float(np.mean(nd[c][npos > 0]))}
        for gi, (lo, hi) in enumerate(GROUPS):
            m = (lens >= lo) & (lens <= hi) & (npos > 0)
            r[f"ndcg_g{gi}"] = float(np.mean(nd[c][m]))
        res.append(r)
        core.append_jsonl(R.TRIALS, {"key": R.spec_key({"phase": "phase6", "fold": "A", "cohort": "val15k", **{k: r[k] for k in ("window", "func", "norm", "w")}, "spec": spec}),
                                     "phase": "phase6", "fold": "A", "cohort": "val15k", "spec": {"hot": {k: r[k] for k in ("window", "func", "norm", "w")}, "base_spec": spec},
                                     "ndcg_at_10": r["ndcg_val15k"], "group_ndcg": [r[f"ndcg_g{g}"] for g in range(3)], "users": int((npos > 0).sum())})
    (OUT / "phase6_val15k.json").write_text(json.dumps({"users_val15k": len(rows), "results": res}, indent=1), encoding="utf-8")
    base = max((r for r in res if r["window"] is None and r["norm"] == "z"), key=lambda r: r["ndcg_val15k"])
    best = max(res, key=lambda r: r["ndcg_val15k"])
    print("val15k plain:", base["ndcg_val15k"], "best:", best, flush=True)
    # per-group best weight for the best (window, func, norm)
    key = (best["window"], best["func"], best["norm"])
    by_group = []
    for gi in range(3):
        cand = [r for r in res if (r["window"], r["func"], r["norm"]) == key or r["window"] is None and r["norm"] == key[2]]
        by_group.append(max(cand, key=lambda r: r[f"ndcg_g{gi}"])["w"])
    out = {"best": best, "plain_same_norm": [r for r in res if r["window"] is None and r["norm"] == best["norm"]][0],
           "w_by_group": by_group, "groups": GROUPS, "spec": spec}
    (OUT / "phase6_best.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


K10 = 10

if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        {"sweep": sweep}[sys.argv[1]]()
