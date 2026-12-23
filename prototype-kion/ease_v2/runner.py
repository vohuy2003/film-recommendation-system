"""Shared driver bits for phases 2-7: trial log, base per-user arrays, fit+evaluate with Gram caching."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E
from data import OUT

TRIALS = OUT / "trials.jsonl"
PERUSER = OUT / "peruser"
BASE_LAMBDA = 2000.0


def spec_key(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True, default=float)


def done_set():
    return {r.get("key") for r in core.read_jsonl(TRIALS) if r.get("key")}


def log_trial(spec: dict, fold: str, cohort: str, result: dict, extra: dict | None = None, save_peruser=True):
    key = spec_key({**spec, "fold": fold, "cohort": cohort})
    rec = {"key": key, "phase": spec.get("phase"), "fold": fold, "cohort": cohort, "spec": spec,
           "ndcg_at_10": float(result["ndcg_at_10"]), "recall_at_10": float(result["recall_at_10_old"]),
           "precision_at_10": float(result["precision_at_10"]), "users": int(result["users"]), **(extra or {})}
    if save_peruser and cohort in ("val_full", "full"):
        name = hashlib.sha1(key.encode()).hexdigest()[:16]
        PERUSER.mkdir(parents=True, exist_ok=True)
        np.save(PERUSER / f"{name}.npy", result["per_user_ndcg"].astype(np.float32))
        rec["peruser"] = name
    core.append_jsonl(TRIALS, rec)
    return rec


def load_peruser(rec):
    return np.load(PERUSER / f"{rec['peruser']}.npy").astype(np.float64)


def base_peruser(fold_name: str) -> np.ndarray:
    """Per-user NDCG of plain EASE lambda=2000 (from phase-1 saved top-10), aligned with cohort order."""
    cohort = "val_full" if fold_name == "A" else "full"
    path = PERUSER / f"base_{fold_name}.npy"
    if path.exists():
        return np.load(path)
    from data import load_fold, read_films
    fold = load_fold(fold_name)
    with np.load(OUT / "val_top10" / f"fold{fold_name}_{cohort}_lam2000.npz") as saved:
        assert np.array_equal(saved["user_ids"], fold.train.user_ids[fold.cohorts[cohort].user_rows])
        res = core.score(saved["recommendations"], fold.cohorts[cohort].labels, per_user=True)
    PERUSER.mkdir(parents=True, exist_ok=True)
    np.save(path, res["per_user_ndcg"])
    return res["per_user_ndcg"]


class GramCache:
    """One Gram file per (fold, X-key); removed with drop()."""
    def __init__(self, fold, key: str, X):
        self.fold, self.key, self.X = fold, key, X
        self.path = E.CACHE / (f"gram_{fold.name}.npy" if key == "bin" else f"gram_{fold.name}_{key}.npy")
        self.mean_diag = None

    def ensure(self):
        if not self.path.exists():
            self.mean_diag = E.build_gram_file(self.X, self.path)
        elif self.mean_diag is None:
            self.mean_diag = float(np.mean(np.asarray(np.load(self.path, mmap_mode="r").diagonal(), dtype=np.float64)))
        return self.mean_diag

    def drop(self):
        if self.key != "bin" and self.path.exists():
            self.path.unlink()


def fit_weights(fold, gram: GramCache, lam_vec, gamma="ease", tag="W"):
    gram.ensure()
    wpath = E.CACHE / f"{tag}_{fold.name}.npy"
    info = E.fit_P(gram.path, wpath, gram.X, lam_vec)
    E.make_weights(wpath, gamma)
    return wpath, info


def run_eval_log(spec, fold, hist, wpath, cohorts, info=None, col_scale=None, extra=None):
    t = perf_counter()
    res = E.evaluate(fold, hist, wpath, cohorts=cohorts, col_scale=col_scale, tag=spec.get("name", ""))
    recs = []
    for c, r in res.items():
        recs.append(log_trial(spec, fold.name, c, r, {"score_seconds": perf_counter() - t,
                                                      **(info or {}), **(extra or {})}))
    return recs
