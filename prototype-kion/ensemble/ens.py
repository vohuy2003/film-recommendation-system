"""Ensemble of the 3 warm members (eSASRec, Mult-VAE, EASE) + optional cold-film slots.

Representation (same for val and test, because test_full only has top-100 files):
  per user, each member contributes its top-100 list; scores are z-scored over those 100 values;
  a film missing from a member's top-100 gets that member's floor (= its lowest z in the list) for the
  weighted sum, and no contribution for RRF.

Commands (run from prototype-kion/ensemble):
  python ens.py prep                      cold-member gates (val) + EASE proxy (val)
  python ens.py tune --ease proxy|final --tag A|B     step 1, step 2, step 3 on val only
  python ens.py test --tag B              ONE-SHOT test with the config locked by `tune --tag B`

Nothing here writes outside prototype-kion/results/ensemble/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent
sys.path.insert(0, str(PROTO / "coldstart"))

from blend import POSITIONS, insert  # noqa: E402
from common import DISCOUNTS, K, build_phase, log, metrics, write_json  # noqa: E402

RES = PROTO / "results"
EOUT = RES / "ensemble"
CACHE = EOUT / "cache"
EASE_EXPORT = RES / "ease_v2" / "export"
KEY = 1 << 24
SEEDS = range(42, 47)

VAL_FILES = {
    "esasrec": [RES / "esasrec/ladder/exports/val_full_top100.npz"],
    "mvae": [RES / "mult_vae_tuning/export_val/val_full_top100_zavg.npz"],
}
TEST_FILES = {
    "esasrec": [RES / f"esasrec/final/seed_{s}/test_full_top100.npz" for s in SEEDS],
    "mvae": [RES / f"mult_vae/kion_tuned_trainval_seed_{s}/test_full_top100.npz" for s in SEEDS],
}
COLD_FILES = {"val": RES / "coldstart/export/val_full_top100.npz", "test": RES / "coldstart/export/test_full_top100.npz"}
MEMBERS = ["esasrec", "mvae", "ease"]
EASE_VARIANT = "ease_best"   # chosen by the EASE thread on val; never picked from its test numbers


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------

def load_top(path, users, L=100):
    z = np.load(path)
    u = z["user_ids"]
    pos = np.searchsorted(u, users)
    if pos.max() >= len(u) or not np.array_equal(u[pos], users):
        raise ValueError(f"{path}: cohort differs")
    return z["top100_ids"][pos][:, :L].astype(np.int64), z["top100_scores"][pos][:, :L].astype(np.float32)


def zrows(s):
    sd = s.std(1, keepdims=True)
    return ((s - s.mean(1, keepdims=True)) / np.maximum(sd, 1e-6)).astype(np.float32)


def ease_final_path(phase):
    name = f"{phase}_full_top100.npz"
    for path in (EASE_EXPORT / EASE_VARIANT / name, EASE_EXPORT / name):
        if path.exists():
            return path
    seen = sorted(str(p.relative_to(EASE_EXPORT)) for p in EASE_EXPORT.rglob("*.npz"))
    raise FileNotFoundError(f"EASE {name}: looked in {EASE_EXPORT / EASE_VARIANT} and {EASE_EXPORT}; "
                            f"npz files present: {seen or 'none'}")


class Pool:
    """Candidate union of several top-100 lists with per-member z (floor if absent) and rank position."""

    def __init__(self, ids_list, z_list, want_pos=True):
        U = ids_list[0].shape[0]
        cand = np.concatenate(ids_list, 1)
        order = np.argsort(cand, 1, kind="stable")
        sc = np.take_along_axis(cand, order, 1)
        dup_s = np.zeros(sc.shape, bool)
        dup_s[:, 1:] = sc[:, 1:] == sc[:, :-1]
        dup = np.zeros_like(dup_s)
        np.put_along_axis(dup, order, dup_s, 1)
        self.cand, self.valid = cand, ~dup
        self.Z, self.pos = [], []
        for ids, z in zip(ids_list, z_list):
            Zm = np.empty(cand.shape, np.float32)
            P = np.empty(cand.shape, np.int16)
            for a in range(0, U, 1000):
                eq = cand[a:a + 1000, :, None] == ids[a:a + 1000, None, :]
                f = eq.any(2)
                p = eq.argmax(2)
                zz = np.take_along_axis(z[a:a + 1000], p, 1)
                Zm[a:a + 1000] = np.where(f, zz, z[a:a + 1000].min(1, keepdims=True))
                P[a:a + 1000] = np.where(f, p, -1)
            self.Z.append(Zm)
            self.pos.append(P)

    def blend(self, w, hot=None, hot_coef=0.0):
        t = np.zeros(self.cand.shape, np.float32)
        for wi, Z in zip(w, self.Z):
            if wi:
                t += np.float32(wi) * Z
        if hot is not None and hot_coef:
            t += np.float32(hot_coef) * hot
        t[~self.valid] = -np.inf
        return t

    def rrf(self, w, k):
        t = np.zeros(self.cand.shape, np.float32)
        for wi, P in zip(w, self.pos):
            if wi:
                t += np.where(P >= 0, np.float32(wi) / (k + P.astype(np.float32) + 1), np.float32(0))
        t[~self.valid] = -np.inf
        return t


def top_positions(t, n=10):
    sel = np.argpartition(-t, n - 1, axis=1)[:, :n]
    sel.sort(axis=1)
    v = np.take_along_axis(t, sel, 1)
    o = np.argsort(-v, axis=1, kind="stable")
    return np.take_along_axis(sel, o, 1)


def fuse_seeds(ids_list, scores_list):
    """Average of per-seed z over the union of top-100 lists -> one top-100 list."""
    if len(ids_list) == 1:
        return ids_list[0], scores_list[0]
    pool = Pool(ids_list, [zrows(s) for s in scores_list])
    t = np.mean(pool.Z, axis=0)
    t[~pool.valid] = -np.inf
    sel = top_positions(t, 100)
    return np.take_along_axis(pool.cand, sel, 1), np.take_along_axis(t, sel, 1)


# ----------------------------------------------------------------------------------------------
# evaluation helpers (vectorised NDCG@10, identical definition to common.metrics)
# ----------------------------------------------------------------------------------------------

class Labels:
    def __init__(self, labels):
        self.n = np.array([len(s) for s in labels])
        rows = np.repeat(np.arange(len(labels)), self.n)
        items = np.fromiter((i for s in labels for i in s), np.int64, int(self.n.sum()))
        self.keys = np.sort(rows.astype(np.int64) * KEY + items)
        cum = np.cumsum(DISCOUNTS)
        self.idcg = np.where(self.n > 0, cum[np.clip(np.minimum(self.n, K) - 1, 0, K - 1)], 1.0)

    def hits(self, ids):
        rows = np.arange(ids.shape[0], dtype=np.int64)[:, None] * KEY
        keys = rows + ids
        idx = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return (self.keys[idx] == keys) & (ids >= 0)

    def ndcg(self, ids10):
        h = self.hits(ids10[:, :K])
        out = (h @ DISCOUNTS) / self.idcg
        out[self.n == 0] = np.nan
        return out


def boot(d, n=1000, seed=0):
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    means = []
    for c in range(0, n, 50):
        means.append(d[rng.integers(0, len(d), (50, len(d)))].mean(1))
    means = np.concatenate(means)
    return {"users": int(len(d)), "mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = (a - b)[~(np.isnan(a) | np.isnan(b))]
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) else 1.0


def compare(a, b):
    out = boot(a - b)
    out["wilcoxon_p"] = wilcoxon_p(a, b)
    return out


def hot_vector(ph):
    recent = ph.history.loc[ph.history.last_watch_dt >= ph.cutoff - np.timedelta64(7, "D")]
    warm_ids = ph.film_ids[ph.warm]
    h = np.log1p(recent.item_id.value_counts().reindex(warm_ids, fill_value=0).to_numpy(np.float32))
    return warm_ids, ((h - h.mean()) / h.std()).astype(np.float32)


def train_share(ph):
    c = ph.history.item_id.value_counts()
    s = c / c.sum()
    return s


def summ(ph, rec, labels, share=None, ncat=None):
    ncat = ncat or int(ph.warm.sum())
    m = metrics(rec, labels, ncat)
    if share is not None:
        sh = share.reindex(rec.ravel()).to_numpy()
        sh = np.where(np.isnan(sh) | (sh <= 0), np.nan, sh)
        m["novelty_at_10"] = float(np.nanmean(-np.log2(sh)))
    return m


# ----------------------------------------------------------------------------------------------
# EASE proxy (lambda 2000, only used until the real EASE export exists; val only)
# ----------------------------------------------------------------------------------------------

def ease_proxy(ph, lam=2000.0):
    import scipy.sparse as sp
    out = CACHE / f"ease_proxy_{ph.name}_full_top100.npz"
    if out.exists():
        return out
    warm = np.flatnonzero(ph.warm)
    col = -np.ones(len(ph.film_ids), np.int64)
    col[warm] = np.arange(len(warm))
    hist = ph.history
    users_all = np.unique(hist.user_id.to_numpy())
    r = np.searchsorted(users_all, hist.user_id.to_numpy())
    c = col[np.searchsorted(ph.film_ids, hist.item_id.to_numpy())]
    X = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(users_all), len(warm)))
    log(f"EASE proxy on {X.shape}")
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = (P / (-np.diag(P))).astype(np.float32)
    B[np.diag_indices_from(B)] = 0
    del G, P
    rows = np.searchsorted(users_all, ph.user_ids)
    ids = np.zeros((len(rows), 100), np.int64)
    vals = np.zeros((len(rows), 100), np.float32)
    fid = ph.film_ids[warm]
    for s in range(0, len(rows), 4000):
        xb = X[rows[s:s + 4000]]
        sc = np.asarray(xb @ B)
        sc[xb.nonzero()] = -np.inf
        part = np.argpartition(-sc, 100, axis=1)[:, :100]
        ps = np.take_along_axis(sc, part, 1)
        o = np.argsort(-ps, axis=1, kind="stable")
        ids[s:s + 4000] = fid[np.take_along_axis(part, o, 1)]
        vals[s:s + 4000] = np.take_along_axis(ps, o, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(out, user_ids=ph.user_ids, top100_ids=ids, top100_scores=vals)
    return out


# ----------------------------------------------------------------------------------------------
# cold member: top ids + absolute gate + early-adopter count (features only, no labels)
# ----------------------------------------------------------------------------------------------

def cold_pack(ph):
    path = CACHE / f"cold_pack_{ph.name}.npz"
    if path.exists():
        z = np.load(path)
        return z["ids"], z["gate"], z["early"]
    from features import build_attributes
    from final import early_adopter_counts
    from member import member_scores
    from scorers import Context
    ctx = Context(ph, build_attributes(), "optimistic")
    rows = np.arange(len(ph.user_ids))
    rs, gate = member_scores(ctx, rows)
    order = np.argsort(-rs, axis=1, kind="stable")[:, :10]
    ids = ctx.cand_ids[order].astype(np.int64)
    g = np.take_along_axis(gate, order, 1)
    ref, _ = load_top(COLD_FILES[ph.name], ph.user_ids)
    log(f"cold pack {ph.name}: top-10 identical to exported member file for "
        f"{float((ids[:, :10] == ref[:, :10]).all(1).mean()):.4f} of users")
    early = early_adopter_counts(ph)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, gate=g, early=early)
    return ids, g, early


# ----------------------------------------------------------------------------------------------
# val tuning
# ----------------------------------------------------------------------------------------------

def simplex(step, n=3):
    m = int(round(1 / step))
    out = []
    for a in range(m + 1):
        for b in range(m + 1 - a):
            if n == 3:
                out.append((a * step, b * step, (m - a - b) * step))
    return out


def load_members(phase, ease_mode, ph):
    users = ph.user_ids
    files = VAL_FILES if phase == "val" else TEST_FILES
    ids_l, z_l, info = [], [], {}
    for name in ["esasrec", "mvae"]:
        tops = [load_top(p, users) for p in files[name]]
        ids, sc = fuse_seeds([t[0] for t in tops], [t[1] for t in tops])
        ids_l.append(ids)
        z_l.append(zrows(sc))
        info[name] = [str(p) for p in files[name]]
    if ease_mode == "proxy":
        p = ease_proxy(ph) if phase == "val" else None
        if p is None:
            raise SystemExit("EASE proxy exists only for val; test needs the final EASE export")
    else:
        p = ease_final_path(phase)
    ids, sc = load_top(p, users)
    ids_l.append(ids)
    z_l.append(zrows(sc))
    info["ease"] = str(p)
    return ids_l, z_l, info


def tune(ease_mode, tag, quick=False):
    t0 = time.time()
    out = EOUT / tag
    out.mkdir(parents=True, exist_ok=True)
    ph = build_phase("val", verbose=False)
    ncat = int(ph.warm.sum())
    ids_l, z_l, info = load_members("val", ease_mode, ph)
    pool = Pool(ids_l, z_l)
    lab = Labels(ph.labels_warm)
    warm_ids, hz = hot_vector(ph)
    hot = hz[np.minimum(np.searchsorted(warm_ids, pool.cand), len(warm_ids) - 1)]
    res = {"tag": tag, "ease_mode": ease_mode, "inputs": info, "cohort_sha256": ph.cohort_hash(),
           "users": len(ph.user_ids)}

    def run(t):
        pos = top_positions(t, 10)
        ids = np.take_along_axis(pool.cand, pos, 1)
        return ids, lab.ndcg(ids)

    # sanity: members alone (also checks the reproduction of known numbers)
    singles = {}
    for name, Z in zip(MEMBERS, pool.Z):
        t = Z.copy()
        t[~pool.valid] = -np.inf
        ids, u = run(t)
        singles[name] = {"ndcg_at_10": float(np.nanmean(u)), "metrics": metrics(ids, ph.labels_warm, ncat)}
        log(f"single {name}: NDCG@10 {np.nanmean(u):.5f} (common.metrics {singles[name]['metrics']['ndcg_at_10']:.5f})")
    res["singles"] = singles
    best_single = max(singles, key=lambda k: singles[k]["ndcg_at_10"])

    # step 1: weighted z blend
    trials = []

    def try_blend(w, hc):
        ids, u = run(pool.blend(w, hot, hc))
        trials.append({"step": 1, "w": list(map(float, w)), "hot": hc, "ndcg": float(np.nanmean(u))})
        return float(np.nanmean(u))

    coarse = 0.25 if quick else 0.1
    for w in simplex(coarse):
        for hc in (0.0, 0.1, 0.3):
            try_blend(w, hc)
    best = max(trials, key=lambda r: r["ndcg"])
    log(f"step1 coarse best {best['w']} hot {best['hot']} -> {best['ndcg']:.5f}")
    # local refinement around the best coarse point
    w0 = np.array(best["w"])
    seen = {(tuple(np.round(r["w"], 3)), r["hot"]) for r in trials}
    steps = np.array([]) if quick else np.arange(-0.1, 0.1001, 0.05)
    for da in steps:
        for db in steps:
            w = np.round(np.array([w0[0] + da, w0[1] + db, 0.0]), 3)
            w[2] = round(1 - w[0] - w[1], 3)
            if (w < -1e-9).any():
                continue
            for hc in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
                if (tuple(w), hc) in seen:
                    continue
                seen.add((tuple(w), hc))
                try_blend(w, hc)
    s1 = max([t for t in trials if t["step"] == 1], key=lambda r: r["ndcg"])
    log(f"step1 best {s1['w']} hot {s1['hot']} -> {s1['ndcg']:.5f}  ({time.time() - t0:.0f}s)")

    # step 2: RRF
    for k in (10, 60) if quick else (10, 30, 60, 100):
        for w in simplex(coarse):
            ids, u = run(pool.rrf(w, k))
            trials.append({"step": 2, "k": k, "w": list(map(float, w)), "ndcg": float(np.nanmean(u))})
    s2 = max([t for t in trials if t["step"] == 2], key=lambda r: r["ndcg"])
    w0 = np.array(s2["w"])
    for da in steps:
        for db in steps:
            w = np.round(np.array([w0[0] + da, w0[1] + db, 0.0]), 3)
            w[2] = round(1 - w[0] - w[1], 3)
            if (w < -1e-9).any():
                continue
            ids, u = run(pool.rrf(w, s2["k"]))
            trials.append({"step": 2, "k": s2["k"], "w": list(map(float, w)), "ndcg": float(np.nanmean(u))})
    s2 = max([t for t in trials if t["step"] == 2], key=lambda r: r["ndcg"])
    log(f"step2 best {s2['w']} k {s2['k']} -> {s2['ndcg']:.5f}  ({time.time() - t0:.0f}s)")
    with open(out / "trials_steps12.jsonl", "w", encoding="utf-8") as f:
        for r in trials:
            f.write(json.dumps(r) + "\n")

    # compare on val_full (paired per user)
    t1 = pool.blend(s1["w"], hot, s1["hot"])
    t2 = pool.rrf(s2["w"], s2["k"])
    ids1, u1 = run(t1)
    ids2, u2 = run(t2)
    tb = pool.Z[MEMBERS.index(best_single)].copy()
    tb[~pool.valid] = -np.inf
    _, ub = run(tb)
    res["step1"] = {**s1, "metrics": metrics(ids1, ph.labels_warm, ncat)}
    res["step2"] = {**s2, "metrics": metrics(ids2, ph.labels_warm, ncat)}
    res["best_single"] = best_single
    res["step1_vs_best_single"] = compare(u1, ub)
    res["step2_vs_best_single"] = compare(u2, ub)
    res["step2_vs_step1"] = compare(u2, u1)
    for name, Z in zip(MEMBERS, pool.Z):
        tt = Z.copy()
        tt[~pool.valid] = -np.inf
        res[f"step1_vs_{name}"] = compare(u1, run(tt)[1])
    use_rrf = res["step2_vs_step1"]["ci95"][0] > 0
    chosen = {"method": "rrf", **{k: s2[k] for k in ("w", "k")}} if use_rrf else \
        {"method": "blend", "w": s1["w"], "hot": s1["hot"]}
    chosen["rule"] = "RRF only if its paired CI over the weighted blend excludes 0 on the positive side"
    res["chosen_main"] = chosen
    log(f"chosen: {chosen['method']}  step1 {u1[~np.isnan(u1)].mean():.5f} step2 {u2[~np.isnan(u2)].mean():.5f}")
    t_main, ids_main, u_main = (t2, ids2, u2) if use_rrf else (t1, ids1, u1)

    # export val_full top100 of the chosen ensemble
    sel = top_positions(t_main, 100)
    np.savez(out / "ensemble_val_full_top100.npz", user_ids=ph.user_ids,
             top100_ids=np.take_along_axis(pool.cand, sel, 1), top100_scores=np.take_along_axis(t_main, sel, 1))

    # step 3: reserved slots for new films
    res["step3"] = step3(ph, ids_main, u_main, out, quick)
    res["seconds"] = round(time.time() - t0, 1)
    write_json(out / "tune.json", res)
    lock = {"tag": tag, "ease_mode": ease_mode, "final": ease_mode == "final" and not quick, "main": chosen,
            "slots_main": res["step3"]["main"], "slots_variant": res["step3"]["variant"],
            "inputs": info, "cohort_sha256_val": ph.cohort_hash()}
    write_json(out / "locked_config.json", lock)
    log(f"saved {out / 'tune.json'} and locked_config.json in {res['seconds']}s")


def ext_eval(ph, rec, lk_all, lk_warm, lk_new):
    return lk_all.ndcg(rec), lk_warm.ndcg(rec), lk_new.ndcg(rec)


def step3(ph, base_ids, base_u, out, quick=False):
    cold_ids, gate, early = cold_pack(ph)
    full = [a | b for a, b in zip(ph.labels_warm, ph.labels_new)]
    lk_all, lk_warm, lk_new = Labels(full), Labels(ph.labels_warm), Labels(ph.labels_new)
    base10 = base_ids[:, :10]
    r0 = lk_all.ndcg(base10)
    grid, rows = [], []
    for gtype in ("none", "cold", "early"):
        for k in (1, 2):
            for where in ("end", "mid", "front"):
                pcts = [0] if gtype == "none" else ([90, 99] if quick else [50, 75, 90, 95, 98, 99, 99.5])
                for pct in pcts:
                    if gtype == "none":
                        g, theta = np.ones((len(ph.user_ids), k), np.float32), 0.0
                    elif gtype == "cold":
                        g = gate[:, :k]
                        theta = float(np.percentile(gate[:, 0], pct))
                    else:
                        g = np.repeat(early[:, None], k, 1)
                        theta = float(np.percentile(early, pct))
                    rec = insert(base10, cold_ids[:, :k], g, k, where, theta)
                    ua, uw, un = ext_eval(ph, rec, lk_all, lk_warm, lk_new)
                    rows.append({"gate": gtype, "k": k, "where": where, "pct": pct, "theta": theta,
                                 "ndcg_all": float(np.nanmean(ua)), "ndcg_warm": float(np.nanmean(uw)),
                                 "ndcg_new": float(np.nanmean(un)), "share_changed": float((rec != base10).any(1).mean())})
    with open(out / "trials_step3.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    best = max(rows, key=lambda r: r["ndcg_all"])
    k0 = {"ndcg_all": float(np.nanmean(r0)), "ndcg_warm": float(np.nanmean(lk_warm.ndcg(base10))),
          "ndcg_new": 0.0}

    def rebuild(c):
        k = c["k"]
        if c["gate"] == "none":
            g = np.ones((len(ph.user_ids), k), np.float32)
        elif c["gate"] == "cold":
            g = gate[:, :k]
        else:
            g = np.repeat(early[:, None], k, 1)
        return insert(base10, cold_ids[:, :k], g, k, c["where"], c["theta"])

    rec = rebuild(best)
    diff = boot(lk_all.ndcg(rec) - r0)
    adopt = diff["ci95"][0] > 0
    log(f"step3 best {best['gate']} k={best['k']} {best['where']} pct={best['pct']}: all {best['ndcg_all']:.5f} vs k0 "
        f"{k0['ndcg_all']:.5f}, diff CI {diff['ci95']} -> {'ADOPT' if adopt else 'keep k=0'}")
    return {"k0": k0, "best": best, "best_vs_k0": diff, "adopt": bool(adopt),
            "main": ({k: best[k] for k in ("gate", "k", "where", "pct", "theta")} if adopt else {"k": 0}),
            "variant": {k: best[k] for k in ("gate", "k", "where", "pct", "theta")},
            "n_trials": len(rows)}


# ----------------------------------------------------------------------------------------------
# one-shot test
# ----------------------------------------------------------------------------------------------

def run_test(tag, rehearsal=False):
    flag = EOUT / "test_done.flag"
    if flag.exists() and not rehearsal:
        sys.exit("Test was already run once; refusing.")
    lock = json.loads((EOUT / tag / "locked_config.json").read_text(encoding="utf-8"))
    if not lock["final"] and not rehearsal:
        sys.exit("Locked config was tuned with the EASE proxy; the test needs a final-EASE lock.")
    t0 = time.time()
    out = EOUT / tag
    phase = "val" if rehearsal else "test"
    ph = build_phase(phase, verbose=False)
    ncat = int(ph.warm.sum())
    ids_l, z_l, info = load_members(phase, "final", ph)
    pool = Pool(ids_l, z_l)
    lab = Labels(ph.labels_warm)
    warm_ids, hz = hot_vector(ph)
    hot = hz[np.minimum(np.searchsorted(warm_ids, pool.cand), len(warm_ids) - 1)]
    main = lock["main"]
    t = pool.rrf(main["w"], main["k"]) if main["method"] == "rrf" else pool.blend(main["w"], hot, main["hot"])
    sel = top_positions(t, 100)
    top100 = np.take_along_axis(pool.cand, sel, 1)
    ens10 = top100[:, :10]
    np.savez(out / f"ensemble_{phase}_full_top100{'_rehearsal' if rehearsal else ''}.npz", user_ids=ph.user_ids, top100_ids=top100,
             top100_scores=np.take_along_axis(t, sel, 1))
    share = train_share(ph)
    r3 = (np.sort(np.random.default_rng(42).choice(ph.user_ids, 3000, replace=False)) if rehearsal
          else np.load(RES / "esasrec/final/seed_42/test3k_top100.npz")["user_ids"])
    rows3 = np.searchsorted(ph.user_ids, r3)
    assert np.array_equal(ph.user_ids[rows3], r3)
    labels3 = [ph.labels_warm[i] for i in rows3]
    lab3 = Labels(labels3)
    res = {"tag": tag, "lock": lock, "inputs": info, "cohort_sha256": ph.cohort_hash(), "users": len(ph.user_ids)}

    def block(name, rec, per_user=None):
        return {"test_full": summ(ph, rec, ph.labels_warm, share, ncat),
                "test3k": summ(ph, rec[rows3], labels3, share, ncat)}

    res["ensemble"] = block("ensemble", ens10)
    base_pu = {}
    # members (seed mean of per-user NDCG for multi-seed members)
    member_files = VAL_FILES if rehearsal else TEST_FILES
    for name, files in (("esasrec", member_files["esasrec"]), ("mvae", member_files["mvae"])):
        per_seed = [load_top(p, ph.user_ids)[0][:, :10] for p in files]
        mets = [summ(ph, r, ph.labels_warm, share, ncat) for r in per_seed]
        res[name] = {"seeds": len(files), "test_full_mean": {k: float(np.mean([m[k] for m in mets]))
                                                          for k in mets[0]},
                     "test_full_sd_ndcg": float(np.std([m["ndcg_at_10"] for m in mets], ddof=1)) if len(mets) > 1 else 0.0}
        base_pu[name] = np.nanmean([lab.ndcg(r) for r in per_seed], axis=0)
    e10 = load_top(ease_final_path(phase), ph.user_ids)[0][:, :10]
    res["ease"] = block("ease", e10)
    base_pu["ease"] = lab.ndcg(e10)
    u_ens = lab.ndcg(ens10)
    sub = np.zeros(len(ph.user_ids), bool)
    sub[rows3] = True
    for name, pu in base_pu.items():
        res[f"ensemble_vs_{name}_test_full"] = compare(u_ens, pu)
        res[f"ensemble_vs_{name}_test3k"] = compare(u_ens[rows3], pu[rows3])
    # step 3
    cold_ids, gate, early = cold_pack(ph)
    full = [a | b for a, b in zip(ph.labels_warm, ph.labels_new)]
    lk_all, lk_warm, lk_new = Labels(full), Labels(ph.labels_warm), Labels(ph.labels_new)
    ncat_ext = int(ph.warm.sum() + ph.new.sum())
    val_gate_ref = json.loads((out / "tune.json").read_text(encoding="utf-8"))["step3"]
    res["step3"] = {}
    variants = {"k0": {"k": 0}, "main": lock["slots_main"], "variant": lock["slots_variant"]}
    r0 = lk_all.ndcg(ens10)
    for name, cfg in variants.items():
        if cfg["k"] == 0:
            rec = ens10
        else:
            k = cfg["k"]
            if cfg["gate"] == "none":
                g, theta = np.ones((len(ph.user_ids), k), np.float32), 0.0
            elif cfg["gate"] == "cold":
                g = gate[:, :k]
                theta = float(np.percentile(gate[:, 0], cfg["pct"]))
            else:
                g = np.repeat(early[:, None], k, 1)
                theta = float(np.percentile(early, cfg["pct"]))
            rec = insert(ens10, cold_ids[:, :k], g, k, cfg["where"], theta)
        ua, uw, un = ext_eval(ph, rec, lk_all, lk_warm, lk_new)
        res["step3"][name] = {"config": cfg, "ndcg_all": float(np.nanmean(ua)), "ndcg_warm": float(np.nanmean(uw)),
                              "ndcg_new": float(np.nanmean(un)), "share_changed": float((rec != ens10).any(1).mean()),
                              "coverage_at_10": float(len(np.unique(rec)) / ncat_ext),
                              "vs_k0": boot(ua - r0)}
    res["seconds"] = round(time.time() - t0, 1)
    write_json(out / ("rehearsal_results.json" if rehearsal else "test_results.json"), res)
    if not rehearsal:
        flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    log(f"{'REHEARSAL on val' if rehearsal else 'TEST'} done: ensemble test_full NDCG@10 {res['ensemble']['test_full']['ndcg_at_10']:.5f}, "
        f"test3k {res['ensemble']['test3k']['ndcg_at_10']:.5f}")


def check():
    """Every input file of tonight's run: exists, readable, right cohort, ids inside the catalogue."""
    problems = []
    test3k = np.load(RES / "esasrec/final/seed_42/test3k_top100.npz")["user_ids"]
    for phase, files in (("val", VAL_FILES), ("test", TEST_FILES)):
        ph = build_phase(phase, verbose=False)
        warm = ph.film_ids[ph.warm]
        paths = {**{k: list(v) for k, v in files.items()}, "cold": [COLD_FILES[phase]]}
        try:
            paths["ease"] = [ease_final_path(phase)]
        except FileNotFoundError as exc:
            problems.append(str(exc))
        for name, ps in paths.items():
            for p in ps:
                try:
                    ids, sc = load_top(p, ph.user_ids)
                    if ids.shape[1] < (10 if name == "cold" else 100):
                        raise ValueError(f"only {ids.shape[1]} items per user")
                    if not np.isfinite(sc).all():
                        raise ValueError("non-finite scores")
                    if name != "cold":
                        if not np.isin(ids, warm).all():
                            raise ValueError("item ids outside the phase catalogue")
                        if (np.diff(np.sort(ids, 1), axis=1) == 0).any():
                            raise ValueError("duplicate items in a list")
                    log(f"OK {phase} {name}: {p.relative_to(RES)} {ids.shape}")
                except Exception as exc:
                    problems.append(f"{phase} {name}: {p}: {type(exc).__name__}: {exc}")
        if phase == "test" and not np.isin(test3k, ph.user_ids).all():
            problems.append("test3k users are not all inside test_full")
        try:
            cold_pack(ph)
            log(f"OK {phase} cold-film gates")
        except Exception as exc:
            problems.append(f"{phase} cold gates: {type(exc).__name__}: {exc}")
    log(f"test already run: {(EOUT / 'test_done.flag').exists()}")
    if problems:
        sys.exit("PREFLIGHT FAILED\n" + "\n".join(problems))
    log("PREFLIGHT OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "prep", "tune", "rehearse", "test"])
    ap.add_argument("--ease", choices=["proxy", "final"], default="proxy")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.cmd == "check":
        check()
    elif a.cmd == "rehearse":
        run_test(a.tag, rehearsal=True)
    elif a.cmd == "prep":
        ph = build_phase("val", verbose=False)
        cold_pack(ph)
        log("cold pack val done")
        ease_proxy(ph)
        log("ease proxy val done")
    elif a.cmd == "tune":
        tune(a.ease, a.tag, a.quick)
    else:
        run_test(a.tag)
