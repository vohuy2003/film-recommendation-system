"""EASE v2 study, phases 0 (reproduction/verification) and 1 (lambda sweep). Validation only.

Usage (cmd, from prototype-kion):
    python -B ease_v2\\search.py phase0
    python -B ease_v2\\search.py phase1 [--lambdas 300 500 ...]
Safe to Ctrl+C: finished trials are in results/ease_v2/trials.jsonl and are skipped on the next run.
Use miniconda python (has psutil, scipy, tqdm, threadpoolctl, torch-cpu).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DATA, OUT, PROTO, load_fold, read_films  # noqa: E402
import core  # noqa: E402
import ease  # noqa: E402
import mult_vae_trainval as mvt  # noqa: E402
from lightgcn_data import K, read_kion  # noqa: E402
from ranking_core import rank_items  # noqa: E402

TRIALS = OUT / "trials.jsonl"
LAMBDAS = (300, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000)
TOL = 1e-6


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fail(message):
    print(f"\nSTOP: {message}", flush=True)
    raise SystemExit(2)


def close(name, got, want, tol=TOL):
    ok = abs(got - want) <= tol
    print(f"  {'OK ' if ok else 'BAD'} {name}: got {got:.10f} want {want:.10f} diff {got - want:+.2e}", flush=True)
    return ok


# ----------------------------------------------------------------------------- phase 0 -------------------
def full_scores(fitter, rows):
    """Dense score matrix (seen = -inf) for a few users; reference path for the top-K comparison."""
    inverse = np.load(fitter.work_path, mmap_mode="r", allow_pickle=False)
    n_items = len(fitter.fold.train.item_ids)
    histories = fitter.matrix[rows].astype(np.float64)
    result = np.empty((len(rows), n_items))
    for first in range(0, n_items, core.SCORE_BLOCK):
        last = min(first + core.SCORE_BLOCK, n_items)
        result[:, first:last] = histories @ ease.weights_from_columns(inverse, np.arange(first, last))
    result[histories.nonzero()] = -np.inf
    return result


def phase0():
    report = {"python": sys.version, "platform": platform.platform(), "threads": core.THREADS}
    all_ok = True
    print("[0a] reproduce old numbers from saved top-10 files (old protocol, test cohort, metrics() of mult_vae_trainval)")
    old_train, splits, _ = read_kion(DATA)
    users, labels = mvt.old_test_labels(old_train, splits["test"])
    report["0a"] = {}
    old = json.loads((PROTO / "results" / "ease" / "test.json").read_text(encoding="utf-8"))["test"]["watch"]
    for name, path in (("mult_vae", PROTO / "results" / "mult_vae" / "kion" / "test_top10.npz"),
                       ("ease", PROTO / "results" / "ease" / "test_top10.npz")):
        with np.load(path) as saved:
            assert np.array_equal(saved["user_ids"], users)
            result = core.score(saved["recommendations"], labels)
        report["0a"][name] = result
        print(f" {name}: recall_old={result['recall_at_10_old']:.6f} ndcg={result['ndcg_at_10']:.6f} users={result['users']}")
    mv_stored = json.loads((PROTO / "results" / "mult_vae" / "kion" / "test_metrics.json").read_text(encoding="utf-8"))["test_watch"]
    print(" stored Mult-VAE test_watch:", {k: v for k, v in mv_stored.items() if "recall" in k or "ndcg" in k})
    all_ok &= close("ease recall (vs results/ease/test.json)", report["0a"]["ease"]["recall_at_10_old"], old["recall_at_10"])
    all_ok &= close("ease ndcg (vs results/ease/test.json)", report["0a"]["ease"]["ndcg_at_10"], old["ndcg_at_10"])
    mv = report["0a"]["mult_vae"]
    for key, stored in (("recall_at_10_old", mv_stored.get("recall_at_10_old", mv_stored.get("recall_at_10"))),
                        ("ndcg_at_10", mv_stored.get("ndcg_at_10"))):
        if stored is not None:
            all_ok &= close(f"mult_vae {key} (vs stored)", mv[key], stored)
    all_ok &= close("mult_vae recall vs brief 12.87%", mv["recall_at_10_old"], 0.1287, 5e-5)
    all_ok &= close("mult_vae ndcg vs brief 0.0907", mv["ndcg_at_10"], 0.0907, 5e-5)
    all_ok &= close("ease recall vs brief 12.08%", report["0a"]["ease"]["recall_at_10_old"], 0.1208, 5e-5)
    all_ok &= close("ease ndcg vs brief 0.0865", report["0a"]["ease"]["ndcg_at_10"], 0.0865, 5e-5)
    del old_train, splits, users, labels
    if not all_ok:
        fail("old numbers not reproduced within tolerance (see BAD lines above)")

    print("[0c] folds and cohorts")
    frame = read_films()
    fold_a = load_fold("A", frame)
    fold_b = load_fold("B", frame)
    audit = json.loads((PROTO / "results" / "lightgcn_diagnosis" / "audit.json").read_text(encoding="utf-8"))
    report["0c"] = {"A": fold_a.info, "B": fold_b.info}
    assert fold_a.cohorts["val3k"].sha256 == audit["cohort_sha256"]["validation"], "val3k hash differs from audit.json"
    assert fold_a.info["train_items"] == 11_531 and fold_a.info["val3k_users"] == 3000
    print(json.dumps(report["0c"], indent=1))

    print("[0b] vectorised top-K vs ranking_core.rank_items on the 3,000 old validation users, lambda=2000")
    fitter = core.Fitter(fold_a)
    try:
        fit_start = perf_counter()
        fit_info = fitter.fit(2000.0)
        fit_seconds = perf_counter() - fit_start
        cohort = fold_a.cohorts["val3k"]
        train = fold_a.train
        vec = fitter.topk(cohort.user_rows, progress="val3k top10")
        mismatches = 0
        for first in tqdm(range(0, len(cohort.user_rows), 500), desc="rank_items check", leave=False):
            rows = cohort.user_rows[first:first + 500]
            scores = full_scores(fitter, rows)
            for local, user in enumerate(rows):
                seen_ids = train.item_ids[train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]]
                ref = rank_items(train.item_ids, scores[local], exclude=seen_ids, tie_break=train.item_counts)
                mismatches += not np.array_equal(ref, vec[first + local])
        print(f"  top-K mismatches vs rank_items: {mismatches} / {len(cohort.user_rows)}")
        with np.load(PROTO / "results" / "ease" / "validation_top10.npz") as saved:
            assert np.array_equal(saved["user_ids"], train.user_ids[cohort.user_rows])
            saved_mismatch = int((saved["recommendations"] != vec).any(axis=1).sum())
        print(f"  mismatches vs old saved results/ease/validation_top10.npz: {saved_mismatch}")
        result = core.score(vec, cohort.labels)
        sel = json.loads((PROTO / "results" / "ease" / "selection.json").read_text(encoding="utf-8"))
        old_val = next(t for t in sel["trials"] if t["lambda"] == 2000.0)["validation"]["watch"]
        ok = close("val3k NDCG@10 lambda=2000 vs old", result["ndcg_at_10"], old_val["ndcg_at_10"])
        ok &= close("val3k Recall@10 lambda=2000 vs old", result["recall_at_10_old"], old_val["recall_at_10"])
        report["0b"] = {"mismatches_vs_rank_items": mismatches, "mismatches_vs_saved_validation_top10": saved_mismatch,
                        "val3k_lambda2000": result, "users": len(cohort.user_rows)}
        if mismatches or saved_mismatch or not ok:
            fail("vectorised top-K / val3k number does not match the old pipeline")

        print("[0d] timing of one configuration on val_full (fit + val3k + val_full)")
        timing = {"fit_seconds": fit_seconds, "fit_numerics": fit_info}
        start = perf_counter()
        fitter.topk(fold_a.cohorts["val3k"].user_rows)
        timing["score_val3k_seconds"] = perf_counter() - start
        start = perf_counter()
        full = fold_a.cohorts["val_full"]
        recs = fitter.topk(full.user_rows, progress="val_full top10")
        timing["score_val_full_seconds"] = perf_counter() - start
        start = perf_counter()
        full_result = core.score(recs, full.labels)
        timing["metric_val_full_seconds"] = perf_counter() - start
        timing["gram_seconds_once_per_fold"] = None
        timing["memory"] = ease.memory()
        timing["total_per_config_seconds"] = (timing["fit_seconds"] + timing["score_val3k_seconds"]
                                              + timing["score_val_full_seconds"] + timing["metric_val_full_seconds"])
        report["0d"] = {"timing": timing, "val_full_lambda2000": full_result, "users": len(full.user_rows)}
        print(f"  val_full lambda=2000: NDCG@10={full_result['ndcg_at_10']:.6f} recall={full_result['recall_at_10_old']:.6f} "
              f"users={full_result['users']}")
        print("  timing:", json.dumps({k: v for k, v in timing.items() if k.endswith("seconds")}, indent=1))
    finally:
        fitter.close()
    report["status"] = "pass"
    save_json(OUT / "phase0.json", report)
    print("phase0 passed; wrote results/ease_v2/phase0.json", flush=True)


# ----------------------------------------------------------------------------- phase 1 -------------------
def done_keys():
    return {(r["phase"], r["fold"], r["cohort"], r["lambda"]) for r in core.read_jsonl(TRIALS)}


def phase1(lambdas):
    frame = read_films()
    folds = {name: load_fold(name, frame) for name in ("A", "B")}
    del frame
    done = done_keys()
    jobs = [(name, lam) for name in ("A", "B") for lam in lambdas]
    for name, lam in tqdm(jobs, desc="phase1 lambda x fold", unit="fit"):
        fold = folds[name]
        wanted = [(("phase1", name, c, float(lam)) in done) for c in fold.cohorts]
        if all(wanted):
            continue
        fitter = core.Fitter(fold)
        try:
            start = perf_counter()
            info = fitter.fit(float(lam))
            fit_seconds = perf_counter() - start
            for cname, cohort in fold.cohorts.items():
                if ("phase1", name, cname, float(lam)) in done:
                    continue
                start = perf_counter()
                recs = fitter.topk(cohort.user_rows, progress=f"{name}/{cname} lam={lam}")
                score_seconds = perf_counter() - start
                result = core.score(recs, cohort.labels)
                top = OUT / "val_top10" / f"fold{name}_{cname}_lam{lam}.npz"
                top.parent.mkdir(parents=True, exist_ok=True)
                np.savez(top, user_ids=fold.train.user_ids[cohort.user_rows], recommendations=recs)
                core.append_jsonl(TRIALS, {
                    "phase": "phase1", "fold": name, "cohort": cname, "lambda": float(lam),
                    "ndcg_at_10": result["ndcg_at_10"], "recall_at_10": result["recall_at_10_old"],
                    "precision_at_10": result["precision_at_10"], "users": result["users"],
                    "cohort_sha256": cohort.sha256, "fit_seconds": fit_seconds, "score_seconds": score_seconds,
                    "weights_max_abs_difference": info["weights_max_abs_difference"],
                    "top10_sha256": core.sha256_file(top)})
                tqdm.write(f"  fold {name} {cname} lambda={lam}: NDCG@10={result['ndcg_at_10']:.6f} "
                           f"Recall@10={result['recall_at_10_old']:.6f} fit={fit_seconds:.0f}s score={score_seconds:.0f}s")
        finally:
            fitter.close()
    summarize()


def summarize():
    rows = core.read_jsonl(TRIALS)
    rows = [r for r in rows if r["phase"] == "phase1"]
    table = {}
    for r in rows:
        table.setdefault(r["lambda"], {})[f"{r['fold']}/{r['cohort']}"] = r["ndcg_at_10"]
    cols = ["A/val3k", "A/val_full", "B/full"]
    lines = ["lambda   " + "  ".join(f"{c:>10}" for c in cols)]
    for lam in sorted(table):
        lines.append(f"{lam:<8g} " + "  ".join(f"{table[lam].get(c, float('nan')):10.6f}" for c in cols))
    print("\n".join(lines))
    best = {c: max((l for l in table if c in table[l]), key=lambda l: (table[l][c], -l), default=None) for c in cols}
    print("best lambda by NDCG@10:", best)
    save_json(OUT / "phase1_summary.json", {"ndcg_at_10": {str(l): table[l] for l in sorted(table)}, "best_lambda": best,
                                           "selection_rule": "max NDCG@10 on A/val_full; ties -> smaller lambda"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("phase0", "phase1", "summary"))
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        with threadpool_limits(limits=core.THREADS, user_api="blas"):
            {"phase0": phase0, "phase1": lambda: phase1(args.lambdas), "summary": summarize}[args.stage]()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed trials are saved; re-run the same command to resume.", flush=True)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
