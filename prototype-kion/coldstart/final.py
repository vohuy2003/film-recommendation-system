"""Lock the configuration, evaluate val (selection numbers) and test ONCE, export the member files.

Locked before test (written to results/coldstart/locked_config.json):
  * member  = z(M1 meta-path, start weights, soft watched_pct, norm 0.5) + 1.0 z(bge profile cos)
              + 1.0 z(popularity prior)       [chosen on val among the grid in trials.jsonl]
  * main top-10 blend: k = 0 (no reserved slot) - best on val; the near-neutral variant
    "k=1 at position 5 when the user is in the top 1% of early-adopters" is also reported.
  * cold candidates = films that go on the shelf in the window (first event inside it).

Usage: python final.py val      (selection numbers + val exports)
       python final.py test     (refuses to run twice unless --force; test is one shot)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from blend import evaluate_extended, insert, load_top
from common import (OUT, build_phase, first_seen, load_events, log, metrics, paired_bootstrap,
                    per_user_ndcg, topk, write_json)
from evalcold import evaluate
from features import build_attributes
from member import LOCKED, member_scores
from popprior import prior_for_phase
from ppr import PPR
from ranker import M1_START, M1_STRUCT
from scorers import Context, zrow

GATE = {"k": 1, "where": "mid", "pct": 99}


def early_adopter_counts(ph) -> np.ndarray:
    events = load_events()
    first = first_seen(events)
    h = ph.history.loc[ph.history.user_id.isin(ph.user_ids)].copy()
    fs = h.item_id.map(first)
    h["early"] = ((h.last_watch_dt - fs).dt.days <= 10) & (fs >= pd.Timestamp("2021-04-01"))
    return h.groupby("user_id").early.sum().reindex(ph.user_ids).fillna(0).to_numpy()


def cold_table(ph, ctx, attrs, rows) -> tuple[dict, dict]:
    """Cold-only metrics for every method + per-user NDCG for paired comparisons."""
    from embed import load_embeddings
    emb = load_embeddings("bge")
    prior = prior_for_phase(attrs, ph)[ctx.cand]
    ppr = PPR(attrs)
    p = ppr.cold_scores(ctx, rows, 0.15, 0.0) / np.power(np.maximum(ppr.degree[ctx.cand], 1e-9), 0.5)[None, :]
    m1 = ctx.metapath(rows, M1_START, None, 1.0, 0.5, "soft")
    em = ctx.embed_profile(rows, emb, pct_weight="soft")
    pop = ctx.constant(rows, prior)
    methods = {
        "random": ctx.random(rows), "newest": ctx.newest(rows), "genre_only (demo cũ)": ctx.genre_only(rows),
        "pop_prior": pop, "M1 meta-path": m1, "M2 bge": em, "M3 PPR": p,
        "M1+M2": zrow(m1) + zrow(em), "M1+pop": zrow(m1) + zrow(pop),
        "FINAL M1+M2+pop": member_scores(ctx, rows)[0],
    }
    table, per_user = {}, {}
    for name, s in methods.items():
        m, pu, _ = evaluate(ctx, s, rows, return_per_user=True)
        table[name], per_user[name] = m, pu
    return table, per_user


def run(name: str, force: bool = False, export_only: bool = False) -> None:
    out = OUT / "final"
    if export_only:
        export(name)
        return
    if name == "test" and (out / "test_results.json").exists() and not force:
        sys.exit("Test was already run once; refusing (use --force only to regenerate identical files).")
    start = time.perf_counter()
    attrs = build_attributes()
    ph = build_phase(name, verbose=False)
    ctx = Context(ph, attrs, "optimistic")
    write_json(OUT / "locked_config.json", {"member": LOCKED, "blend_main": {"k": 0}, "blend_variant": GATE,
                                            "candidates": "films first seen in the window",
                                            "locked_at": "2026-12-12, before any test run"})
    res = {"phase": name, "counts": ph.counts}
    # 1. cold-only table
    cc = ph.cold_cohort
    table, pu = cold_table(ph, ctx, attrs, cc)
    res["cold_only"] = table
    res["paired_vs_M1"] = paired_bootstrap(pu["FINAL M1+M2+pop"], pu["M1 meta-path"])
    res["paired_vs_genre"] = paired_bootstrap(pu["FINAL M1+M2+pop"], pu["genre_only (demo cũ)"])
    res["paired_vs_pop"] = paired_bootstrap(pu["FINAL M1+M2+pop"], pu["pop_prior"])
    try:
        from scipy.stats import wilcoxon
        a, b = pu["FINAL M1+M2+pop"], pu["genre_only (demo cũ)"]
        mask = ~(np.isnan(a) | np.isnan(b))
        res["wilcoxon_vs_genre_p"] = float(wilcoxon(a[mask], b[mask]).pvalue)
    except Exception as exc:  # pragma: no cover
        res["wilcoxon_vs_genre_p"] = str(exc)
    for k, v in table.items():
        log(f"{name} cold-only {k:24s} NDCG {v['ndcg_at_10']:.4f} Hit {v['hitrate_at_10']:.4f} Recall {v['recall_at_10_min_k']:.4f}")
    # 2. member scores for the whole cohort + exports
    ids, extra = export(name, ph, ctx)
    res.update(extra)
    # 3. blend into the (proxy) ensemble on the extended catalog
    proxy = OUT / "proxy" / f"{name}_full_top100.npz"
    if proxy.exists():
        base = load_top(proxy, ph.user_ids)[:, :10]
        ncat = int(ph.warm.sum() + ph.new.sum())
        r0 = evaluate_extended(base, ph.labels_warm, ph.labels_new, ncat)
        n_early = early_adopter_counts(ph)
        theta = np.percentile(n_early, GATE["pct"])
        rec = insert(base, ids, np.repeat(n_early[:, None], 2, 1), GATE["k"], GATE["where"], theta)
        r1 = evaluate_extended(rec, ph.labels_warm, ph.labels_new, ncat)
        full = [a | b for a, b in zip(ph.labels_warm, ph.labels_new)]
        res["blend_proxy"] = {"k0": r0, "gated_k1": r1,
                              "share_users_changed": float((rec != base).any(1).mean()),
                              "paired_gated_minus_k0": paired_bootstrap(per_user_ndcg(rec, full), per_user_ndcg(base, full))}
        log(f"{name} blend proxy: k0 all {r0['all']['ndcg_at_10']:.5f} | gated all {r1['all']['ndcg_at_10']:.5f}")
    res["seconds"] = round(time.perf_counter() - start, 1)
    write_json(out / f"{name}_results.json", res)
    log(f"saved {out / f'{name}_results.json'}")


def export(name: str, ph=None, ctx=None):
    """Member scores for the whole cohort -> protocol files (no labels are read here)."""
    if ph is None:
        ph = build_phase(name, verbose=False)
        ctx = Context(ph, build_attributes(), "optimistic")
    extra = {}
    rows = np.arange(len(ph.user_ids))
    rs, gate = member_scores(ctx, rows)
    order = np.argsort(-rs, axis=1, kind="stable")[:, :100]
    ids, sc = ctx.cand_ids[order], np.take_along_axis(rs, order, 1)
    meta = json.dumps({"member": "coldstart (M1+bge+pop prior)", "phase": name, "candidates": len(ctx.cand_ids),
                       "cohort_sha256": ph.cohort_hash(), "note": "top100 holds only cold (new-on-shelf) films; "
                       "join with other members by item_id"})
    exp = OUT / "export"
    exp.mkdir(parents=True, exist_ok=True)
    cohort = "val_full" if name == "val" else "test_full"
    np.savez(exp / f"{cohort}_top100.npz", user_ids=ph.user_ids, top100_ids=ids, top100_scores=sc, meta=meta)
    if name == "val":
        sub = np.sort(np.random.default_rng(42).choice(ph.user_ids, 15_000, replace=False))
        pos = np.searchsorted(ph.user_ids, sub)
        np.savez(exp / "val15k_scores.npz", user_ids=sub, item_ids=ctx.cand_ids, scores=rs[pos], meta=meta)
    else:
        from lightgcn_data import read_kion
        from common import DATA
        old_train, splits, _ = read_kion(DATA)
        t3 = np.sort(old_train.user_ids[splits["test"].user_rows])
        pos = np.searchsorted(ph.user_ids, t3)
        inside = (pos < len(ph.user_ids)) & (ph.user_ids[np.minimum(pos, len(ph.user_ids) - 1)] == t3)
        extra["test3k_in_test_full"] = int(inside.sum())
        t3 = t3[inside]
        pos = pos[inside]
        np.savez(exp / "test3k_top100.npz", user_ids=t3, top100_ids=ids[pos], top100_scores=sc[pos], meta=meta)
        np.savez(exp / "test3k_scores.npz", user_ids=t3, item_ids=ctx.cand_ids, scores=rs[pos], meta=meta)
    log(f"exported {name} member files to {exp}")
    return ids, extra


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["val", "test"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="only (re)write the member .npz files, no metrics")
    a = ap.parse_args()
    run(a.phase, a.force, a.export_only)
