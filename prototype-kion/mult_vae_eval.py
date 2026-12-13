"""Evaluator for the Mult-VAE tuning study: cohorts, labels, vectorised top-100 and per-user metrics.

Protocol (films only): train <= 2021-08-04, val 2021-08-05..08-14, test 2021-08-15..08-22.
  val_full  : every user with >= 3 train films and >= 1 val film that is in the train catalog
              (same code path as sequence_data.full_cohort, so its sha256 equals eSASRec's val_full_sha256).
  test_full : same rule on the train+val history (read_trainval) and the test window.
  test3k    : the original 3,000 test users (lightgcn_data.read_kion), scored against the train+val model.
Labels: films of the window that are in the catalog and not already in the user's history.
  "expanded" (main test label) = all such films; "same" = expanded restricted to the ORIGINAL (train<=08-04) catalog.
Users whose label set is empty are excluded from every metric (as in mult_vae.watch_metrics / mult_vae_trainval.metrics).

Metrics at K=10 (per-user arrays, NaN for users without labels):
  ndcg      DCG / IDCG(min(K,|R|)) with 1/log2(rank+1) discounts          (identical to the old code)
  recall    hits / min(K,|R|)          recall_old = hits / |R|             (old formula, kept for comparison)
  precision hits / K
  map       AP@K = sum_i [rel_i * (hits in top i) / i] / min(K,|R|)
  hit_rate  1 if any hit
Aggregate-only:
  coverage  distinct films in the evaluated users' top-10 / catalog size
  novelty   mean over evaluated users and top-10 films of -log2(p_i), p_i = train_count_i / sum(train_count)
            (p_i = share of ALL training interactions that are film i; catalog = the model's catalog)

Run `python -B mult_vae_eval.py check` for the no-training verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sequence_data
from lightgcn_data import K, TEST_START, EvalSplit, TrainData, read_kion
from mult_vae import DATA, RESULTS, Config, MultVAE, dense_batch, file_hash, load_weights, seen_rows, top10
from mult_vae_trainval import old_test_labels, read_trainval
from ranking_core import rank_items

HERE = Path(__file__).resolve().parent
DISCOUNTS = 1.0 / np.log2(np.arange(2, K + 2))
IDEALS = np.r_[0.0, np.cumsum(DISCOUNTS)]
METRICS = ("ndcg", "recall", "recall_old", "precision", "map", "hit_rate")
SUBSET_SEED = 42
VAL_SUBSET = 20_000
VAL15K = 15_000
SAMPLING_CODE = (
    "def sample_user_ids(sorted_user_ids, n, seed=42):\n"
    "    ids = np.sort(np.asarray(sorted_user_ids))\n"
    "    return np.sort(np.random.default_rng(seed).choice(ids, n, replace=False))"
)


def sample_user_ids(sorted_user_ids: np.ndarray, n: int, seed: int = SUBSET_SEED) -> np.ndarray:
    ids = np.sort(np.asarray(sorted_user_ids))
    return np.sort(np.random.default_rng(seed).choice(ids, n, replace=False))


# ----------------------------------------------------------------------------- labels / cohorts
@dataclass
class Labels:
    indptr: np.ndarray      # (U+1,) CSR over cohort users
    indices: np.ndarray     # item rows (catalog index)

    def sizes(self) -> np.ndarray:
        return np.diff(self.indptr)

    def take(self, positions: np.ndarray) -> "Labels":
        parts = [self.indices[self.indptr[p]:self.indptr[p + 1]] for p in positions]
        sizes = np.array([len(part) for part in parts], dtype=np.int64)
        return Labels(np.r_[0, np.cumsum(sizes)].astype(np.int64),
                      np.concatenate(parts) if parts else np.empty(0, dtype=np.int64))

    def restrict(self, item_mask: np.ndarray) -> "Labels":
        keep = item_mask[self.indices]
        owner = np.repeat(np.arange(len(self.indptr) - 1), self.sizes())
        sizes = np.bincount(owner[keep], minlength=len(self.indptr) - 1)
        return Labels(np.r_[0, np.cumsum(sizes)].astype(np.int64), self.indices[keep])


@dataclass
class Cohort:
    name: str
    user_rows: np.ndarray                 # rows in TrainData
    user_ids: np.ndarray
    labels: dict[str, Labels]             # "main" (+ "same" for test cohorts)


def labels_from_sets(train: TrainData, user_rows: np.ndarray, watch: list[set[int]]) -> Labels:
    """Item-row label CSR with the user's own history removed."""
    parts = []
    for user, truth in zip(user_rows, watch, strict=True):
        parts.append(np.array(sorted(truth.difference(seen_rows(train, user).tolist())), dtype=np.int64))
    sizes = np.array([len(part) for part in parts], dtype=np.int64)
    return Labels(np.r_[0, np.cumsum(sizes)], np.concatenate(parts) if len(parts) else np.empty(0, dtype=np.int64))


def cohort_sha(train: TrainData, user_rows: np.ndarray) -> str:
    return hashlib.sha256(train.user_ids[user_rows].astype("<i8", copy=False).tobytes()).hexdigest()


def make_cohort(name: str, train: TrainData, split: EvalSplit) -> Cohort:
    return Cohort(name, split.user_rows, train.user_ids[split.user_rows],
                  {"main": labels_from_sets(train, split.user_rows, split.watch)})


def subset(cohort: Cohort, user_ids: np.ndarray, name: str) -> Cohort:
    positions = np.searchsorted(cohort.user_ids, user_ids)
    if not np.array_equal(cohort.user_ids[positions], user_ids):
        raise ValueError(f"{name}: users missing from {cohort.name}.")
    return Cohort(name, cohort.user_rows[positions], user_ids,
                  {key: lab.take(positions) for key, lab in cohort.labels.items()})


def build_val_context(frame: pd.DataFrame | None = None):
    """train (<=08-04) + val_full + val_subset20k + val15k cohorts."""
    frame = sequence_data.read_films() if frame is None else frame
    train, splits, counts = read_kion(DATA)
    window = frame.loc[frame.last_watch_dt.ge(pd.Timestamp("2021-08-05"))
                       & frame.last_watch_dt.lt(pd.Timestamp(TEST_START)), ["user_id", "item_id", "watched_pct"]]
    full = make_cohort("val_full", train, sequence_data.full_cohort(train, window))
    val3k = make_cohort("val3k", train, splits["validation"])
    sub = subset(full, sample_user_ids(full.user_ids, VAL_SUBSET), "val_subset20k")
    val15 = subset(full, sample_user_ids(full.user_ids, VAL15K), "val15k")
    return train, {"val_full": full, "val_subset20k": sub, "val15k": val15, "val3k": val3k}, counts


def build_test_context(frame: pd.DataFrame | None = None):
    """train+val history, test_full and test3k cohorts, each with main("expanded") and "same" labels."""
    frame = sequence_data.read_films() if frame is None else frame
    old_train, splits, _ = read_kion(DATA)
    original_users, _ = old_test_labels(old_train, splits["test"])
    old_ids = old_train.item_ids.copy()
    del old_train
    train, _edges = read_trainval(DATA)
    del _edges
    window = frame.loc[frame.last_watch_dt.ge(pd.Timestamp(TEST_START)), ["user_id", "item_id", "watched_pct"]]
    full = make_cohort("test_full", train, sequence_data.full_cohort(train, window))
    in_old_catalog = np.isin(train.item_ids, old_ids)
    full.labels["same"] = full.labels["main"].restrict(in_old_catalog)
    t3k = subset(full, np.sort(original_users), "test3k")
    if not np.array_equal(t3k.user_ids, original_users):
        raise AssertionError("Original test users are not sorted ascending / not in test_full.")
    return train, {"test_full": full, "test3k": t3k}


# ----------------------------------------------------------------------------- scoring
def _mask_seen(logits: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(history > 0, float("-inf"))


def _zscore(logits: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Per-user z-score over the non-seen films; seen films stay -inf."""
    keep = history <= 0
    count = keep.sum(dim=1, keepdim=True)
    mean = (logits * keep).sum(dim=1, keepdim=True) / count
    var = (((logits - mean) * keep) ** 2).sum(dim=1, keepdim=True) / count
    return _mask_seen((logits - mean) / var.sqrt().clamp_min(1e-12), history)


@torch.inference_mode()
def score_cohort(models: list[MultVAE], train: TrainData, user_rows: np.ndarray, device: torch.device,
                 batch_size: int = 512, k: int = 100, scores_sink=None):
    """Top-k films per user (full catalog, history excluded), ties = score, then item count, then item id.

    One model -> raw logits. Several models -> mean of per-user z-scores. Returns
    (top_rows int32 (U,k), top_scores float32 (U,k), scores_sink, tie_fallbacks). `scores_sink` is an optional
    float32 (U,N) array-like (e.g. a np.memmap) that receives the full score rows with seen = -inf.
    """
    if k < 11:
        raise ValueError("k must be >= 11 so that ties across the top-10 boundary can be detected.")
    for model in models:
        model.eval()
    n_items = len(train.item_ids)
    top_rows = np.empty((len(user_rows), k), dtype=np.int32)
    top_scores = np.empty((len(user_rows), k), dtype=np.float32)
    fallbacks = 0
    for start in range(0, len(user_rows), batch_size):
        users = user_rows[start:start + batch_size]
        history = dense_batch(train, users, device)
        raw = [model(history)[0] for model in models]
        if len(raw) == 1:
            logits = raw[0]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite recommendation logits.")
            logits = _mask_seen(logits, history)
        else:
            if not all(torch.isfinite(r).all() for r in raw):
                raise RuntimeError("Non-finite recommendation logits.")
            logits = _mask_seen(torch.stack([_zscore(r, history) for r in raw]).mean(dim=0), history)
        values, indices = torch.topk(logits, k, dim=1)
        values, indices = values.cpu().numpy(), indices.cpu().numpy().astype(np.int64)
        order = np.lexsort((indices, -train.item_counts[indices], -values), axis=-1)
        values = np.take_along_axis(values, order, axis=1)
        indices = np.take_along_axis(indices, order, axis=1)
        crossing = np.flatnonzero(values[:, k - 1] == values[:, 9])
        if len(crossing):                  # a tie spills past the candidate list: exact slow path
            dense = logits.cpu().numpy()
            for row in crossing:
                ranked = rank_items(train.item_ids, dense[row], exclude=train.item_ids[seen_rows(train, users[row])],
                                    limit=k, tie_break=train.item_counts)
                indices[row] = np.searchsorted(train.item_ids, ranked)
                values[row] = dense[row][indices[row]]
            fallbacks += len(crossing)
        top_rows[start:start + len(users)] = indices
        top_scores[start:start + len(users)] = values
        if scores_sink is not None:
            scores_sink[start:start + len(users)] = logits.cpu().numpy()
    return top_rows, top_scores, scores_sink, fallbacks


# ----------------------------------------------------------------------------- metrics
def user_metrics(top_rows: np.ndarray, labels: Labels, n_items: int) -> dict[str, np.ndarray]:
    top = np.asarray(top_rows[:, :K], dtype=np.int64)
    users = len(top)
    sizes = labels.sizes()
    owner = np.repeat(np.arange(users, dtype=np.int64), sizes)
    keys = np.sort(owner * n_items + labels.indices.astype(np.int64))
    query = np.arange(users, dtype=np.int64)[:, None] * n_items + top
    if len(keys):
        found = np.searchsorted(keys, query)
        relevant = keys[np.minimum(found, len(keys) - 1)] == query
    else:
        relevant = np.zeros_like(query, dtype=bool)
    hits = relevant.sum(axis=1)
    valid = sizes > 0
    capped = np.minimum(sizes, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = {
            "ndcg": (relevant * DISCOUNTS).sum(axis=1) / IDEALS[capped],
            "recall": hits / capped,
            "recall_old": hits / sizes,
            "precision": hits / K,
            "map": ((relevant.cumsum(axis=1) / np.arange(1, K + 1)) * relevant).sum(axis=1) / capped,
            "hit_rate": (hits > 0).astype(np.float64),
        }
    return {name: np.where(valid, values, np.nan) for name, values in result.items()}


def aggregate(per_user: dict[str, np.ndarray], top_rows: np.ndarray, item_counts: np.ndarray) -> dict:
    valid = np.isfinite(per_user["ndcg"])
    shown = np.asarray(top_rows[valid, :K], dtype=np.int64)
    share = item_counts / item_counts.sum()
    novelty = -np.log2(share)
    out = {"users": int(valid.sum())}
    out.update({f"{name}_at_10": float(np.mean(per_user[name][valid])) for name in METRICS})
    out["coverage_at_10"] = float(len(np.unique(shown)) / len(item_counts))
    out["novelty_at_10"] = float(novelty[shown].mean())
    out["hits"] = int(round(float((per_user["precision"][valid] * K).sum())))
    return out


def evaluate(models: list[MultVAE], train: TrainData, cohort: Cohort, device: torch.device, label: str = "main",
             batch_size: int = 512):
    top_rows, top_scores, _, fallbacks = score_cohort(models, train, cohort.user_rows, device, batch_size)
    per_user = user_metrics(top_rows, cohort.labels[label], len(train.item_ids))
    return aggregate(per_user, top_rows, train.item_counts), per_user, top_rows


def quick_ndcg(models, train, cohort, device, batch_size=512) -> float:
    """Selection metric only (cheap): mean NDCG@10 over users with labels."""
    top_rows, _, _, _ = score_cohort(models, train, cohort.user_rows, device, batch_size, k=K + 1)
    return float(np.nanmean(user_metrics(top_rows, cohort.labels["main"], len(train.item_ids))["ndcg"]))


# ----------------------------------------------------------------------------- export
def write_npz(path: Path, arrays: dict, big: dict | None = None) -> str:
    """Uncompressed .npz; `big` arrays (e.g. memmaps) are streamed in chunks so they never sit in RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, array in arrays.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as target:
                np.lib.format.write_array(target, np.ascontiguousarray(array), allow_pickle=False)
        for name, array in (big or {}).items():
            with archive.open(name + ".npy", "w", force_zip64=True) as target:
                np.lib.format.write_array_header_1_0(target, {"descr": np.lib.format.dtype_to_descr(array.dtype),
                                                              "fortran_order": False, "shape": tuple(array.shape)})
                for start in range(0, len(array), 500):
                    target.write(np.ascontiguousarray(array[start:start + 500]).tobytes())
    pending.replace(path)
    return file_hash(path)


def export_npz(path: Path, train: TrainData, user_rows: np.ndarray, top_rows: np.ndarray, top_scores: np.ndarray,
               scores=None) -> str:
    """user_ids, item_ids (catalog), top100_ids, top100_scores [, scores float32 (U,N), seen = -inf]."""
    arrays = dict(user_ids=train.user_ids[user_rows], item_ids=train.item_ids,
                  top100_ids=train.item_ids[top_rows], top100_scores=top_scores.astype(np.float32))
    return write_npz(path, arrays, {"scores": scores} if scores is not None else None)


def scores_memmap(path: Path, users: int, items: int) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(users, items))


# ----------------------------------------------------------------------------- check
def _rescore(recommendations: np.ndarray, item_ids: np.ndarray, labels: Labels, item_counts) -> dict:
    rows = np.searchsorted(item_ids, recommendations)
    assert np.array_equal(item_ids[rows], recommendations), "Recommended film missing from catalog."
    return aggregate(user_metrics(rows, labels, len(item_ids)), rows, item_counts)


def check():
    started = time.perf_counter()
    report = {}
    # 1) old checkpoint-free rescoring of results/mult_vae/kion/test_top10.npz with the ORIGINAL labels
    old_train, splits, _ = read_kion(DATA)
    users, label_sets = old_test_labels(old_train, splits["test"])
    parts = [np.sort(np.searchsorted(old_train.item_ids, sorted(s))) for s in label_sets]
    sizes = np.array([len(p) for p in parts])
    old_labels = Labels(np.r_[0, np.cumsum(sizes)], np.concatenate(parts))
    with np.load(RESULTS / "kion" / "test_top10.npz") as saved:
        assert np.array_equal(saved["user_ids"], users)
        result = _rescore(saved["recommendations"], old_train.item_ids, old_labels, old_train.item_counts)
    report["rescore_kion_test"] = result
    print("1) kion/test_top10.npz:", json.dumps(result), flush=True)
    ok = (abs(result["recall_at_10"] - 0.1287) < 5e-5 or abs(result["recall_old_at_10"] - 0.1287) < 5e-5) \
        and abs(result["ndcg_at_10"] - 0.0907) < 5e-5
    print("   expected Recall@10 12.87% / NDCG@10 0.0907 ->", "OK" if ok else "MISMATCH", flush=True)
    assert ok, "Old test rescoring does not reproduce 12.87% / 0.0907."

    # 2) the old script still prints the old numbers
    old_run = subprocess.run([sys.executable, "-B", str(HERE / "mult_vae_trainval.py"), "check"],
                             capture_output=True, text=True, cwd=HERE, check=True).stdout
    old_numbers = json.loads(old_run)
    print("2) mult_vae_trainval.py check:", json.dumps(old_numbers), flush=True)
    assert abs(old_numbers["ndcg_at_10"] - 0.0907) < 5e-5
    report["old_check_stdout"] = old_numbers

    # 3) cohorts
    frame = sequence_data.read_films()
    train, val, counts = build_val_context(frame)
    val_sha = cohort_sha(train, val["val_full"].user_rows)
    esasrec = json.loads((HERE / "results" / "esasrec" / "smoke" / "run.json").read_text(encoding="utf-8"))
    expected = [v for key, v in _walk(esasrec) if key == "val_full_sha256"][0]
    report["val"] = {"val_full_users": len(val["val_full"].user_ids), "val_full_sha256": val_sha,
                     "esasrec_val_full_sha256": expected, "val_subset20k_users": len(val["val_subset20k"].user_ids),
                     "val15k_users": len(val["val15k"].user_ids), "val3k_users": len(val["val3k"].user_ids),
                     "val_full_eval_users": int((val["val_full"].labels["main"].sizes() > 0).sum()),
                     "train_items": len(train.item_ids)}
    print("3) val:", json.dumps(report["val"]), flush=True)
    assert val_sha == expected, "val_full hash differs from eSASRec's val_full_sha256."
    test_train, test = build_test_context(frame)
    report["test"] = {"test_full_users": len(test["test_full"].user_ids),
                      "test_full_sha256": cohort_sha(test_train, test["test_full"].user_rows),
                      "test3k_sha256": cohort_sha(test_train, test["test3k"].user_rows),
                      "test_full_eval_users_expanded": int((test["test_full"].labels["main"].sizes() > 0).sum()),
                      "test_full_eval_users_same": int((test["test_full"].labels["same"].sizes() > 0).sum()),
                      "test3k_users": len(test["test3k"].user_ids), "trainval_items": len(test_train.item_ids)}
    print("   test:", json.dumps(report["test"]), flush=True)

    # 4) rescore the train+val test export with both label variants
    with np.load(RESULTS / "kion_trainval_gpu" / "test_top10.npz") as saved:
        assert np.array_equal(saved["user_ids"], test["test3k"].user_ids)
        recs = saved["recommendations"]
    for variant, label, want in (("same", "same", 0.10177), ("expanded", "main", 0.10053)):
        got = _rescore(recs, test_train.item_ids, test["test3k"].labels[label], test_train.item_counts)
        report[f"rescore_trainval_{variant}"] = got
        print(f"4) kion_trainval_gpu {variant}:", json.dumps(got), flush=True)
        assert abs(got["ndcg_at_10"] - want) < 5e-5, f"{variant}: NDCG {got['ndcg_at_10']} != {want}"

    # 5) vectorised top-100 vs rank_items on the 3,000 val users with trial_01/best.pt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    selection = json.loads((RESULTS / "kion" / "selection.json").read_text(encoding="utf-8"))
    config = Config(**selection["config"])
    model = load_weights(RESULTS / "kion" / "trial_01" / "best.pt", len(train.item_ids), config, device)
    t0 = time.perf_counter()
    reference = top10(model, train, EvalSplit(val["val3k"].user_rows, [], [], 0), config.eval_batch_size, device)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    rows, _, _, fallbacks = score_cohort([model], train, val["val3k"].user_rows, device, batch_size=config.eval_batch_size)
    t_vec = time.perf_counter() - t0
    same = np.array_equal(train.item_ids[rows[:, :K]], reference)
    report["topk_vs_rank_items"] = {"identical_first10": bool(same), "users": len(rows), "tie_fallbacks": fallbacks,
                                    "rank_items_seconds": t_ref, "vectorised_seconds": t_vec}
    print("5) top-k vs rank_items:", json.dumps(report["topk_vs_rank_items"]), flush=True)
    assert same, "Vectorised top-10 differs from rank_items."
    sub_ndcg = float(np.nanmean(user_metrics(rows, val["val3k"].labels["main"], len(train.item_ids))["ndcg"]))
    print(f"   val3k NDCG@10 of trial_01 via new evaluator: {sub_ndcg:.6f} (selection.json: "
          f"{selection['validation_watch']['3+']['ndcg_at_10']:.6f})", flush=True)
    report["seconds"] = time.perf_counter() - started
    out = HERE / "results" / "mult_vae_tuning"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_check.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print("ALL CHECKS PASSED", flush=True)


def _walk(value, key=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v, key)
    else:
        yield key, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check",))
    parser.parse_args()
    check()
