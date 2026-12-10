"""Train and score binary EASE on the shared Kion film benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import scipy
from scipy.linalg.lapack import get_lapack_funcs
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_info, threadpool_limits

from lightgcn_data import COHORT_SEED, K, read_kion
from ranking_core import rank_items


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "kion-learning" / "data_en.zip"
OUT = HERE / "results" / "ease"
CHECKPOINT = OUT / "inverse_lower.npy"
DEFAULT_LAMBDAS = (100.0, 500.0, 2000.0, 8000.0)
GRAM_BLOCK = 192
SCORE_BLOCK = 384
THREADS = 4
MIB = 1024**2
POTRF, POTRS, POTRI = get_lapack_funcs(("potrf", "potrs", "potri"), dtype=np.float32)
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2, dtype=np.float64))
IDEALS = np.r_[0, DISCOUNTS.cumsum()]


def array_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def memory():
    process = psutil.Process().memory_info()
    return {
        "working_set_mib": round(process.rss / MIB, 1),
        "process_peak_working_set_mib": round(getattr(process, "peak_wset", process.rss) / MIB, 1),
        "process_peak_commit_mib": round(process.peak_pagefile / MIB, 1) if hasattr(process, "peak_pagefile") else None,
        "system_available_ram_mib": round(psutil.virtual_memory().available / MIB, 1),
        "system_free_swap_mib": round(psutil.swap_memory().free / MIB, 1),
    }


def inputs(path):
    start = perf_counter()
    train, splits, counts = read_kion(path)
    matrix = csr_matrix(
        (np.ones(train.item_rows.size, dtype=np.float32), train.item_rows, train.user_indptr),
        shape=(len(train.user_ids), len(train.item_ids)),
    )
    return train, splits, counts, matrix, perf_counter() - start


def check_protocol(train, splits, counts):
    audit = load_json(HERE / "results" / "lightgcn_diagnosis" / "audit.json")
    comparison = load_json(HERE / "results" / "evaluation_comparison.json")
    provenance = {"dataset_sha256": digest(DATA), "counts": counts, "dates": audit["dates"], "cohort_seed": COHORT_SEED}
    assert counts == audit["counts"] and provenance["dataset_sha256"] == audit["dataset_sha256"]
    provenance["catalog_sha256"] = array_digest(train.item_ids)
    provenance["cohort_sha256"] = {}
    for name, split in splits.items():
        expected = comparison["cohorts"][name]["3+"]
        cohort_hash = array_digest(train.user_ids[split.user_rows])
        assert cohort_hash == expected["sampled_user_ids_sha256"] == audit["cohort_sha256"][name]
        assert len(split.user_rows) == 3000 and min(train.user_counts[split.user_rows]) >= 3
        assert sum(map(len, split.watch)) == expected["watch_positives"]
        for user, positives in zip(split.user_rows, split.watch):
            seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
            assert positives and positives.isdisjoint(seen)
        provenance["cohort_sha256"][name] = cohort_hash
    print(f"Verified {counts['train_items']:,} films, {counts['train_interactions']:,} train pairs and both cohorts", flush=True)
    return provenance


def build_gram(matrix, path, item_counts):
    n_items = matrix.shape[1]
    gram = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_items, n_items), fortran_order=True)
    transpose = matrix.T.tocsr()
    for first in range(0, n_items, GRAM_BLOCK):
        last = min(first + GRAM_BLOCK, n_items)
        gram[:, first:last] = (transpose[first:last] @ matrix).toarray().T
    np.testing.assert_array_equal(gram.diagonal(), item_counts)
    gram.flush()


def require_inplace(result, buffer, info, operation):
    if info != 0:
        raise np.linalg.LinAlgError(f"{operation} failed (LAPACK info={info})")
    if not np.shares_memory(result, buffer):
        raise MemoryError(f"{operation} made a dense copy instead of working in place")


def inverse_columns(inverse, columns):
    result = np.empty((len(inverse), len(columns)), dtype=np.float64)
    for offset, column in enumerate(columns):
        result[:column, offset] = inverse[column, :column]
        result[column:, offset] = inverse[column:, column]
    return result


def weights_from_columns(inverse, columns):
    result = inverse_columns(inverse, columns)
    positions = np.arange(len(columns))
    diagonal = result[columns, positions].copy()
    if not (np.isfinite(result).all() and np.all(diagonal > 0)):
        raise np.linalg.LinAlgError("Invalid inverse coefficients")
    result /= -diagonal
    result[columns, positions] = 0
    return result


def sampled_reference(factor, matrix, regularization, columns):
    matrix64 = matrix.astype(np.float64)
    rhs = np.zeros((matrix.shape[1], len(columns)), dtype=np.float64)
    rhs[columns, np.arange(len(columns))] = 1

    def solve(values):
        solution, info = POTRS(factor, np.array(values, dtype=np.float32, order="F"), lower=1, overwrite_b=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"Sampled Cholesky solve failed (LAPACK info={info})")
        return solution.astype(np.float64)

    solution = solve(rhs)
    for _ in range(3):
        residual = rhs - (matrix64.T @ (matrix64 @ solution) + regularization * solution)
        solution += solve(residual)
    refined_error = float(np.max(np.abs(rhs - (matrix64.T @ (matrix64 @ solution) + regularization * solution))))
    if refined_error > 1e-8 or not np.isfinite(refined_error):
        raise np.linalg.LinAlgError(f"Float64 refinement residual is too large: {refined_error}")
    return solution, refined_error


def fit_inverse(gram_path, work_path, matrix, regularization, item_counts):
    start = perf_counter()
    gram = np.load(gram_path, mmap_mode="r", allow_pickle=False)
    work = np.lib.format.open_memmap(work_path, mode="w+", dtype=np.float32, shape=gram.shape, fortran_order=True)
    for column in range(len(work)):
        work[column:, column] = gram[column:, column]
    del gram
    np.fill_diagonal(work, work.diagonal() + regularization)
    factor, info = POTRF(work, lower=1, clean=0, overwrite_a=1)
    require_inplace(factor, work, info, "spotrf")
    columns = np.unique(np.r_[np.argsort(-item_counts)[:2], np.random.default_rng(COHORT_SEED).choice(len(work), min(3, len(work)), replace=False)])
    reference, refined_error = sampled_reference(factor, matrix, regularization, columns)
    inverse, info = POTRI(factor, lower=1, overwrite_c=1)
    require_inplace(inverse, work, info, "spotri")
    actual = inverse_columns(inverse, columns)
    positive_diagonal = np.diag(work)[columns].astype(np.float64)
    reference_diagonal = reference[columns, np.arange(len(columns))]
    inverse_error = float(np.max(np.abs(actual - reference)))
    weight_error = float(np.max(np.abs(actual / positive_diagonal - reference / reference_diagonal)))
    if not np.isfinite(weight_error) or weight_error > 5e-4:
        raise np.linalg.LinAlgError(f"Sampled coefficient error is too large: {weight_error}")
    work.flush()
    return {
        "fit_seconds_including_check_and_checkpoint_flush": perf_counter() - start,
        "checked_item_rows": columns.tolist(), "refined_solution_max_abs_residual": refined_error,
        "inverse_max_abs_difference": inverse_error, "weights_max_abs_difference": weight_error,
    }


def recommendations(matrix, users, item_ids, popularity, inverse, block=SCORE_BLOCK, limit=K):
    histories = matrix[users].astype(np.float64)
    top_ids = [np.empty(0, dtype=np.int64) for _ in users]
    top_scores = [np.empty(0, dtype=np.float64) for _ in users]
    for first in range(0, len(item_ids), block):
        last = min(first + block, len(item_ids))
        weights = weights_from_columns(inverse, np.arange(first, last))
        scores = histories @ weights
        scores[histories[:, first:last].nonzero()] = -np.inf
        for index, row in enumerate(scores):
            ids = np.r_[top_ids[index], item_ids[first:last]]
            values = np.r_[top_scores[index], row]
            tie = popularity[np.searchsorted(item_ids, ids)]
            chosen = rank_items(ids, values, limit=limit, tie_break=tie)
            top_ids[index] = np.sort(chosen) if last < len(item_ids) else chosen
            top_scores[index] = values[np.searchsorted(ids, top_ids[index])]
    return np.asarray(top_ids)


def evaluate(train, split, ranks):
    assert ranks.shape == (len(split.user_rows), K)
    rows = np.searchsorted(train.item_ids, ranks)
    np.testing.assert_array_equal(train.item_ids[rows], ranks)
    popular = set(np.argsort(-train.item_counts, kind="stable")[:100])
    recall, ndcg, tail_hits = [], [], []
    for user, prediction, positives in zip(split.user_rows, rows, split.watch):
        seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
        assert len(set(prediction)) == K and set(prediction).isdisjoint(seen)
        hits = np.array([item in positives for item in prediction])
        recall.append(float(hits.sum() / len(positives)))
        ndcg.append(float(hits @ DISCOUNTS / IDEALS[min(K, len(positives))]))
        tail_hits.append(sum(item not in popular and item in positives for item in prediction))
    sizes = train.user_counts[split.user_rows]

    def summarize(mask):
        count = int(mask.sum())
        return {"users": count, "recall_at_10": float(np.mean(np.asarray(recall)[mask])) if count else None,
                "ndcg_at_10": float(np.mean(np.asarray(ndcg)[mask])) if count else None,
                "hits_outside_train_top100": int(np.sum(np.asarray(tail_hits)[mask]))}

    return {"watch": summarize(sizes >= 3), "groups": {
        "3-5": summarize(sizes <= 5), "6-10": summarize((sizes >= 6) & (sizes <= 10)), "11+": summarize(sizes >= 11),
    }}


def score_split(train, split, matrix, inverse_path):
    start = perf_counter()
    inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
    ranks = recommendations(matrix, split.user_rows, train.item_ids, train.item_counts, inverse)
    return ranks, evaluate(train, split, ranks), perf_counter() - start


def export_split(path, train, split, ranks):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as target:
        np.savez(target, user_ids=train.user_ids[split.user_rows], recommendations=ranks)
    temp.replace(path)


def toy_check(directory):
    values = np.array([[1, 1, 0], [0, 1, 1], [0, 1, 0], [0, 1, 0]], dtype=np.float64)
    matrix = csr_matrix(values.astype(np.float32))
    counts = values.sum(axis=0).astype(np.int64)
    gram_path, work_path = directory / "toy_gram.npy", directory / "toy_inverse.npy"
    build_gram(matrix, gram_path, counts)
    fit_inverse(gram_path, work_path, matrix, 1, counts)
    inverse = np.load(work_path, allow_pickle=False)
    weights = weights_from_columns(inverse, np.arange(3))
    expected = np.array([[0, 1 / 2, -1 / 9], [2 / 9, 0, 2 / 9], [-1 / 9, 1 / 2, 0]])
    gram = values.T @ values
    system = gram + np.eye(3)
    kron_solution = np.linalg.solve(np.kron(np.eye(3), system), np.eye(3).ravel(order="F")).reshape((3, 3), order="F")
    ridge = np.zeros((3, 3))
    for column in range(3):
        keep = np.arange(3) != column
        ridge[keep, column] = np.linalg.solve(system[np.ix_(keep, keep)], gram[keep, column])
    np.testing.assert_allclose(inverse_columns(inverse, np.arange(3)), kron_solution, atol=2e-7, rtol=0)
    np.testing.assert_allclose(weights, ridge, atol=2e-7, rtol=0)
    np.testing.assert_allclose(weights, expected, atol=2e-7, rtol=0)
    np.testing.assert_array_equal(weights.diagonal(), np.zeros(3))
    np.testing.assert_allclose(np.array([1, 0, 0]) @ weights, expected[0], atol=2e-7, rtol=0)
    ids = np.array([11, 20, 45, 78, 99])
    popularity = np.array([25, 9, 36, 36, 5])
    history = csr_matrix([[1, 0, 0, 0, 0]], dtype=np.float32)
    simple = np.eye(5)
    simple[1:, 0] = [0.1, 0.1, 0.1, 0.5]
    expected_rank = np.array([[45, 78, 20]])
    for block in (1, 2, 5):
        np.testing.assert_array_equal(recommendations(history, [0], ids, popularity, simple, block=block, limit=3), expected_rank)
    return {"kronecker_ridge_and_hand_values": "pass", "seen_negative_and_tied_ranking": "pass"}


def checks():
    start = perf_counter()
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        directory = Path(temp)
        toy = toy_check(directory)
        toy_zip = directory / "smoke.zip"
        films = pd.read_csv(DATA.with_name("sample_films.csv"), usecols=["item_id"]).assign(content_type="film")
        with zipfile.ZipFile(toy_zip, "w") as archive:
            archive.writestr("data_en/items_en.csv", films.to_csv(index=False))
            archive.write(DATA.with_name("sample_interactions.csv"), "data_en/interactions.csv")
        train, splits, counts, matrix, read_seconds = inputs(toy_zip)
        gram, model = directory / "smoke_gram.npy", directory / "smoke_inverse.npy"
        build_gram(matrix, gram, train.item_counts)
        diagnostics = fit_inverse(gram, model, matrix, 100, train.item_counts)
        valid = splits["validation"]
        ranks, smoke_metrics, score_seconds = score_split(train, valid, matrix, model)
        reference = weights_from_columns(np.load(model, mmap_mode="r", allow_pickle=False), np.arange(len(train.item_ids)))
        for user, rank in zip(valid.user_rows[:20], ranks[:20]):
            scores = (matrix[user].astype(np.float64) @ reference)[0]
            ids = train.item_ids[matrix[user].indices]
            np.testing.assert_array_equal(rank, rank_items(train.item_ids, scores, exclude=ids, tie_break=train.item_counts))
        export = directory / "validation_top10.npz"
        export_split(export, train, valid, ranks)
        with np.load(export, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["user_ids"], train.user_ids[valid.user_rows])
            np.testing.assert_array_equal(data["recommendations"], ranks)
    result = {"code_sha256": digest(Path(__file__)), "toy": toy, "smoke": {
        "counts": counts, "validation": smoke_metrics, "read_seconds": read_seconds, "score_seconds": score_seconds,
        "first_20_ranks_equal_to_unblocked_scoring": True, "numerics": diagnostics,
    }, "elapsed_seconds": perf_counter() - start, "memory": memory()}
    save_json(OUT / "checks.json", result)
    print(f"Checks passed, including smoke on {counts['train_items']:,} train films", flush=True)


def tune(lambdas):
    if (OUT / "selection.json").exists():
        raise FileExistsError("A selection already exists in results/ease")
    code_hash = digest(Path(__file__))
    if load_json(OUT / "checks.json")["code_sha256"] != code_hash:
        raise RuntimeError("Run checks on this version before tuning")
    initial_memory = memory()
    if initial_memory["system_available_ram_mib"] < 650 or initial_memory["system_free_swap_mib"] < 1024:
        raise MemoryError(f"Insufficient free RAM or page file for full Kion: {initial_memory}")
    print(f"Starting full Kion with {initial_memory['system_available_ram_mib']:.0f} MiB available RAM", flush=True)
    start = perf_counter()
    train, splits, counts, matrix, read_seconds = inputs(DATA)
    provenance = check_protocol(train, splits, counts)
    validation = splits["validation"]
    del splits
    trials = []
    best = None
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        directory = Path(temp)
        gram, candidate = directory / "gram.npy", directory / "inverse.npy"
        gram_start = perf_counter()
        build_gram(matrix, gram, train.item_counts)
        gram_seconds = perf_counter() - gram_start
        setup = {"read_and_csr_seconds": read_seconds, "gram_seconds": gram_seconds, "memory_initial": initial_memory,
                 "memory_after_gram": memory(), "provenance": provenance, "code_sha256": code_hash,
                 "environment": {"python": sys.version, "executable": sys.executable, "os": platform.platform(),
                                 "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                                 "blas": threadpool_info(), "cpu_threads_limit": THREADS},
                 "model": {"fit": "float32 lower triangle POTRF/POTRI in one file-mapped array", "score_dtype": "float64",
                           "gram_block": GRAM_BLOCK, "score_block": SCORE_BLOCK, "steps_per_lambda": 1, "epochs": 0,
                           "lambdas": lambdas, "seed": COHORT_SEED}}
        save_json(OUT / "setup.json", setup)
        print(f"Gram built in {gram_seconds:.1f}s. Memory: {memory()}", flush=True)
        for regularization in lambdas:
            trial_start = perf_counter()
            numerics = fit_inverse(gram, candidate, matrix, regularization, train.item_counts)
            ranks, metrics, score_seconds = score_split(train, validation, matrix, candidate)
            trial = {"lambda": regularization, "seed": COHORT_SEED, "epochs": 0, "closed_form_steps": 1,
                     "validation": metrics, "validation_seconds": score_seconds, "numerics": numerics,
                     "trial_seconds": perf_counter() - trial_start, "memory": memory()}
            trial_path = OUT / f"trial_{regularization:g}.json"
            save_json(trial_path, trial)
            trials.append(trial)
            if best is None or (-metrics["watch"]["ndcg_at_10"], regularization) < (
                -best["validation"]["watch"]["ndcg_at_10"], best["lambda"]
            ):
                best = trial
                candidate.replace(CHECKPOINT)
                export_split(OUT / "validation_top10.npz", train, validation, ranks)
            else:
                candidate.unlink()
            print(f"lambda={regularization:g}: NDCG@10={metrics['watch']['ndcg_at_10']:.7f}, "
                  f"Recall@10={metrics['watch']['recall_at_10']:.7f}, {trial['trial_seconds']:.1f}s, "
                  f"peak WS {trial['memory']['process_peak_working_set_mib']:.0f} MiB", flush=True)
    np.savez(OUT / "catalog.npz", item_ids=train.item_ids, train_counts=train.item_counts)
    save_json(OUT / "selection.json", {"selection_metric": "validation watch NDCG@10; smaller lambda on exact ties",
              "best": best, "trials": trials, "elapsed_seconds": perf_counter() - start,
              "memory": memory(), "setup_sha256": digest(OUT / "setup.json"), "checkpoint_sha256": digest(CHECKPOINT),
              "validation_top10_sha256": digest(OUT / "validation_top10.npz"), "catalog_artifact_sha256": digest(OUT / "catalog.npz")})
    print(f"Locked lambda={best['lambda']:g}; test remains separate", flush=True)


def test():
    selection_path = OUT / "selection.json"
    selection = load_json(selection_path)
    assert digest(OUT / "setup.json") == selection["setup_sha256"]
    setup = load_json(OUT / "setup.json")
    assert digest(Path(__file__)) == setup["code_sha256"]
    assert digest(CHECKPOINT) == selection["checkpoint_sha256"]
    assert digest(OUT / "validation_top10.npz") == selection["validation_top10_sha256"]
    assert digest(OUT / "catalog.npz") == selection["catalog_artifact_sha256"]
    start = perf_counter()
    train, splits, counts, matrix, read_seconds = inputs(DATA)
    assert check_protocol(train, splits, counts) == setup["provenance"]
    ranks, metrics, score_seconds = score_split(train, splits["test"], matrix, CHECKPOINT)
    export_split(OUT / "test_top10.npz", train, splits["test"], ranks)
    result = {"lambda": selection["best"]["lambda"], "selection_sha256": digest(selection_path), "test": metrics,
              "test_top10_sha256": digest(OUT / "test_top10.npz"), "read_and_csr_seconds": read_seconds,
              "test_seconds": score_seconds, "elapsed_seconds": perf_counter() - start, "memory": memory()}
    save_json(OUT / "test.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "tune", "test"))
    parser.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    args = parser.parse_args()
    if any(not np.isfinite(value) or value <= 0 for value in args.lambdas) or len(set(args.lambdas)) != len(args.lambdas):
        parser.error("lambdas must be distinct, finite positives")
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=THREADS, user_api="blas"):
        if args.stage == "check":
            checks()
        elif args.stage == "tune":
            tune(args.lambdas)
        else:
            test()


if __name__ == "__main__":
    main()
