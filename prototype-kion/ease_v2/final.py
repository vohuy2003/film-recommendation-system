"""Lock, export (val phase), and test-once (train+val phase) for the locked EASE v2 configurations.

python -B ease_v2/final.py lock     # phase7_choice.json -> locked_config_<name>.json (+hash) + freeze_log.json
python -B ease_v2/final.py val      # val-phase exports (fold A: learned <=04/08)
python -B ease_v2/final.py test     # ONE test run per locked config (refuses to overwrite) + comparison vs Mult-VAE
"""
from __future__ import annotations
import datetime as dt, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R, pipeline as PL, phase6 as P6
import mult_vae_eval as ev
from data import OUT, Fold, build_train, load_fold, read_films, to_matrix
from lightgcn_data import K

EXPORT = OUT / "export"
MV = OUT.parent / "mult_vae"
CUT = {"A": "2021-08-05", "T": "2021-08-15"}
PER_USER = ("ndcg", "recall", "recall_old", "precision", "map", "hit_rate")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def lock():
    choice = json.loads((OUT / "phase7_choice.json").read_text(encoding="utf-8"))
    log = {}
    for name, spec in choice["configs"].items():
        path = OUT / f"locked_config_{name}.json"
        if path.exists():
            raise FileExistsError(f"{path} already frozen")
        body = {"name": name, "spec": spec, "protocol": "docs/GIAO_THUC_CHAM_DIEM.md", "frozen_at": dt.datetime.now().isoformat(timespec="seconds")}
        body["config_sha256"] = sha({k: v for k, v in body.items() if k != "frozen_at"})
        path.write_text(json.dumps(body, indent=1), encoding="utf-8")
        log[name] = {"config_sha256": body["config_sha256"], "file_sha256": core.sha256_file(path)}
    (OUT / "freeze_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log, indent=1))


def load_locked():
    log = json.loads((OUT / "freeze_log.json").read_text(encoding="utf-8"))
    out = {}
    for name, h in log.items():
        path = OUT / f"locked_config_{name}.json"
        if core.sha256_file(path) != h["file_sha256"]:
            raise ValueError(f"{path} changed after freezing")
        out[name] = json.loads(path.read_text(encoding="utf-8"))["spec"]
    return out


# ----------------------------------------------------------------------------------------- scoring ---------
def score_rows(fold, pairs, mat, spec, user_rows, n=100, dense=None, label=""):
    """Top-n item ROWS + scores for user_rows with the full locked model (EASE [+future] [+beta] [+hot])."""
    hot = spec.get("hot")
    feat = P6.hot_feature(pairs, hot["window"], hot["func"]) if hot else None
    cs = None if mat["col_scale"] is None else mat["col_scale"].astype(np.float32)
    rank, _ = core.tie_ranks(fold.train.item_counts)
    rows = np.empty((len(user_rows), n), dtype=np.int64)
    vals = np.empty((len(user_rows), n), dtype=np.float32)
    for start, S in E.dense_chunks(mat["w"], fold, mat["H"], user_rows, chunk=1500):
        if cs is not None:
            S *= cs[None, :]
        if hot:
            Sn = P6.normalise(S, hot["norm"]); fin = np.isfinite(Sn)
            S = Sn + np.float32(hot["w"]) * feat[None, :]
            S[~fin] = -np.inf
        chosen = core.topk_exact(S, rank, n)
        sl = slice(start, start + len(S))
        rows[sl] = chosen
        vals[sl] = np.take_along_axis(S, chosen, axis=1)
        if dense is not None:
            dense[sl] = S
        print(f"  {label} {start + len(S)}/{len(user_rows)}", end="\r", flush=True)
    assert np.isfinite(vals).all()
    return rows, vals


def sink(path, users, items):
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(users, items))


README = {"arrays": {"user_ids": "int64 user ids, ascending, rows of every other array",
                     "item_ids": "int64 catalog film ids; column j of `scores` is item_ids[j]",
                     "top100_ids": "int64 (U,100) film ids, best first (tie-break: score, train count, smaller id)",
                     "top100_scores": "float32 (U,100) scores of top100_ids",
                     "scores": "float32 (U,N) full catalog scores, films in the user's history = -inf"},
          "important": "Raw EASE scores have NO fixed scale and differ between configurations (hot blend configs are in the "
                       "user-normalised+hot scale). An ensemble must z-score / rank-normalise per user over the non-seen films. "
                       "Catalog differs between phases (val 11,531 films, test 11,718): join on item_id.",
          "val15k_sampling_code": ev.SAMPLING_CODE if hasattr(ev, "SAMPLING_CODE") else "ev.sample_user_ids(val_full_user_ids, 15000, seed=42)",
          "deterministic": "EASE is closed-form: no seeds."}


def val_phase():
    specs = load_locked()
    frame = read_films()
    train, cohorts, _ = ev.build_val_context(frame)
    fold = load_fold("A", frame)
    assert np.array_equal(train.item_ids, fold.train.item_ids) and np.array_equal(train.user_ids, fold.train.user_ids)
    pairs = E.Pairs(frame, fold, CUT["A"])
    full, v15 = cohorts["val_full"], cohorts["val15k"]
    assert np.array_equal(full.user_rows, fold.cohorts["val_full"].user_rows)
    for name, spec in specs.items():
        folder = EXPORT / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "val_metrics.json").exists():
            continue
        mat = PL.materialize(spec, fold, pairs, f"fin_{name}", lam_mode="abs")
        rows, vals = score_rows(fold, pairs, mat, spec, full.user_rows, 100, label=f"{name} val_full")
        pu = ev.user_metrics(rows, full.labels["main"], len(train.item_ids))
        agg = ev.aggregate(pu, rows, train.item_counts)
        ev.write_npz(folder / "val_full_top100.npz", dict(user_ids=full.user_ids, item_ids=train.item_ids,
                     top100_ids=train.item_ids[rows], top100_scores=vals))
        tmp = E.CACHE / f"_val15k_{name}.npy"
        dense = sink(tmp, len(v15.user_rows), len(train.item_ids))
        rows15, vals15 = score_rows(fold, pairs, mat, spec, v15.user_rows, 100, dense=dense, label=f"{name} val15k")
        ev.write_npz(folder / "val15k_scores.npz", dict(user_ids=v15.user_ids, item_ids=train.item_ids,
                     top100_ids=train.item_ids[rows15], top100_scores=vals15), {"scores": dense})
        del dense; tmp.unlink()
        (folder / "README_scores.json").write_text(json.dumps({**README, "phase": "val", "config": name}, indent=1), encoding="utf-8")
        (folder / "val_metrics.json").write_text(json.dumps({"val_full": agg, "config": name, "spec": spec}, indent=1), encoding="utf-8")
        print(f"{name}: val_full NDCG@10 {agg['ndcg_at_10']:.6f} Recall@10 {agg['recall_at_10']:.5f}", flush=True)


# ----------------------------------------------------------------------------------------- test ------------
def mv_reference(users_full):
    """Per-user test_full expanded NDCG of Mult-VAE (old config seed 42; tuned config seeds 42-46 mean)."""
    ref = {}
    z = np.load(MV / "kion_trainval_seed_42_rescored" / "per_user_metrics.npz")
    assert np.array_equal(z["test_full_user_ids"], users_full)
    ref["mult_vae_old_seed42"] = z["test_full__expanded__ndcg"].astype(np.float64)
    ref["mult_vae_old_seed42_3k"] = z["test3k__expanded__ndcg"].astype(np.float64)
    arrs, arrs3 = [], []
    for seed in (42, 43, 44, 45, 46):
        z = np.load(MV / f"kion_tuned_trainval_seed_{seed}" / "per_user_metrics.npz")
        arrs.append(z["test_full__expanded__ndcg"].astype(np.float64)); arrs3.append(z["test3k__expanded__ndcg"].astype(np.float64))
    ref["mult_vae_tuned_5seed_mean"] = np.mean(arrs, axis=0)
    ref["mult_vae_tuned_5seed_mean_3k"] = np.mean(arrs3, axis=0)
    return ref


def compare(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = (a - b)[ok]
    p = float(wilcoxon(d[d != 0]).pvalue) if (d != 0).any() else 1.0
    mean, lo, hi = E.paired_ci(a, b)
    return {"mean_diff_ndcg": mean, "ci95": [lo, hi], "wilcoxon_p": p, "users": int(ok.sum()), "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def test_phase():
    specs = load_locked()
    frame = read_films()
    train_ev, cohorts = ev.build_test_context(frame)
    train = build_train(frame, CUT["T"])
    for attr in ("user_ids", "item_ids", "item_rows", "user_indptr", "item_counts"):
        assert np.array_equal(getattr(train, attr), getattr(train_ev, attr)), attr
    fold = Fold("T", train, to_matrix(train))
    pairs = E.Pairs(frame, fold, CUT["T"])
    full, t3k = cohorts["test_full"], cohorts["test3k"]
    ref = mv_reference(full.user_ids)
    # positions of test3k users inside test_full (reference arrays for 3k are in test3k order)
    comparison = {}
    for name, spec in specs.items():
        folder = EXPORT / name
        if (folder / "test_metrics.json").exists():
            raise FileExistsError(f"{folder}: test already run, refusing to overwrite")
        folder.mkdir(parents=True, exist_ok=True)
        log = OUT / "test_log.json"
        entries = json.loads(log.read_text())["entries"] if log.exists() else []
        entries.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "config": name, "action": "test opened"})
        log.write_text(json.dumps({"note": "every time the test window is opened, in order", "entries": entries}, indent=1))
        mat = PL.materialize(spec, fold, pairs, f"test_{name}", lam_mode="abs")
        n_items = len(train.item_ids)
        tmp = E.CACHE / f"_test3k_{name}.npy"
        dense = sink(tmp, len(t3k.user_rows), n_items)
        rows3, vals3 = score_rows(fold, pairs, mat, spec, t3k.user_rows, 100, dense=dense, label=f"{name} test3k")
        rowsf, valsf = score_rows(fold, pairs, mat, spec, full.user_rows, 100, label=f"{name} test_full")
        metrics, per = {}, {}
        for cname, coh, rows in (("test3k", t3k, rows3), ("test_full", full, rowsf)):
            metrics[cname] = {}
            for lab_name, key in (("expanded", "main"), ("same", "same")):
                pu = ev.user_metrics(rows, coh.labels[key], n_items)
                metrics[cname][lab_name] = ev.aggregate(pu, rows, train.item_counts)
                for m in PER_USER:
                    per[f"{cname}__{lab_name}__{m}"] = pu[m].astype(np.float32)
        np.savez(folder / "per_user_metrics.npz", test3k_user_ids=t3k.user_ids, test_full_user_ids=full.user_ids, **per)
        ev.write_npz(folder / "test3k_top100_scores.npz", dict(user_ids=t3k.user_ids, item_ids=train.item_ids,
                     top100_ids=train.item_ids[rows3], top100_scores=vals3), {"scores": dense})
        ev.write_npz(folder / "test_full_top100.npz", dict(user_ids=full.user_ids, item_ids=train.item_ids,
                     top100_ids=train.item_ids[rowsf], top100_scores=valsf))
        del dense; tmp.unlink()
        cmp = {}
        for rname, arr in ref.items():
            mine = per["test3k__expanded__ndcg"] if rname.endswith("_3k") or "3k" in rname else per["test_full__expanded__ndcg"]
            cmp[rname] = compare(mine.astype(np.float64), arr)
        comparison[name] = cmp
        (folder / "README_scores.json").write_text(json.dumps({**README, "phase": "test", "config": name, "test_full_users": len(full.user_ids),
                                                                "test3k_users": len(t3k.user_ids)}, indent=1), encoding="utf-8")
        (folder / "test_metrics.json").write_text(json.dumps({"config": name, "spec": spec, "metrics": metrics, "vs_mult_vae": cmp,
                                                              "lam_base": mat["lam_base"]}, indent=1), encoding="utf-8")
        e, s3 = metrics["test_full"]["expanded"], metrics["test3k"]
        print(f"{name}: test_full expanded NDCG@10 {e['ndcg_at_10']:.5f} Recall@10 {e['recall_at_10']:.5f} | test3k expanded "
              f"NDCG {s3['expanded']['ndcg_at_10']:.5f} Recall(min-k) {s3['expanded']['recall_at_10']:.5f} same-label Recall_old {s3['same']['recall_old_at_10']:.5f}", flush=True)
    (OUT / "comparison_vs_mult_vae.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        {"lock": lock, "val": val_phase, "test": test_phase}[sys.argv[1]]()
