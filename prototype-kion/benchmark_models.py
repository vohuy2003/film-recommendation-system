"""Compare validation-selected Kion film rankers on the shared chronological split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import user_metrics
from itemknn import ItemKNN
from lightgcn_data import K, TEST_START, TRAIN_END, VALIDATION_END, read_kion
from ranking_core import rank_items


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "kion-learning" / "data_en.zip"
RESULTS = ROOT / "results"
BENCHMARK = RESULTS / "model_benchmark.json"
CANDIDATES = ("ease", "bpr_mf", "mult_vae", "lightgcl", "lightgcn")
MODEL_FOLDERS = {
    "ease": "ease",
    "bpr_mf": "bpr_mf/kion_cuda",
    "mult_vae": "mult_vae/kion",
    "lightgcl": "lightgcl/kion",
    "lightgcn": "lightgcn_benchmark",
}


def history(train, row):
    return train.item_rows[train.user_indptr[row]:train.user_indptr[row + 1]]


def load_ranks(path, train, split):
    with np.load(path, allow_pickle=False) as artifact:
        np.testing.assert_array_equal(artifact["user_ids"], train.user_ids[split.user_rows])
        ranks = artifact["recommendations"]
    if ranks.dtype.kind not in "iu" or ranks.shape != (len(split.user_rows), K):
        raise ValueError(f"{path} must contain exactly {K} integer recommendations per user")
    if not np.isin(ranks, train.item_ids).all():
        raise ValueError(f"{path} contains a film outside the training catalog")
    if np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0):
        raise ValueError(f"{path} contains duplicate recommendations")
    for user, ranking in zip(split.user_rows, ranks, strict=True):
        if np.isin(ranking, train.item_ids[history(train, user)]).any():
            raise ValueError(f"{path} recommends a training-history film")
    return ranks


def reference_ranks(train, splits, audit):
    knn = ItemKNN.load(RESULTS / "itemknn_neighbors.npz")
    np.testing.assert_array_equal(knn.item_ids, train.item_ids)
    path = RESULTS / "lightgcn_diagnosis" / "embeddings_d32.npz"
    with np.load(path, allow_pickle=False) as artifact:
        np.testing.assert_array_equal(artifact["user_ids"], train.user_ids)
        np.testing.assert_array_equal(artifact["item_ids"], train.item_ids)
        user_embeddings = artifact["user_embeddings"]
        item_embeddings = artifact["item_embeddings"]
    result = {}
    for name, split in splits.items():
        user_ids = train.user_ids[split.user_rows].astype("<i8", copy=False)
        if hashlib.sha256(user_ids.tobytes()).hexdigest() != audit["cohort_sha256"][name]:
            raise ValueError(f"Unexpected {name} users for the saved baselines")
        rankings = {"itemknn": [], "lightgcn": []}
        for start in range(0, len(split.user_rows), 128):
            users = split.user_rows[start : start + 128]
            scores = user_embeddings[users] @ item_embeddings.T
            for row, model_scores in zip(users, scores, strict=True):
                seen = train.item_ids[history(train, row)]
                for model, values in (("itemknn", knn.score_history(seen)), ("lightgcn", model_scores)):
                    ranking = rank_items(train.item_ids, values, exclude=seen, tie_break=train.item_counts)
                    rankings[model].append(ranking)
        result[name] = {model: np.asarray(rows) for model, rows in rankings.items()}
    return result


def evaluate_predictions(train, split, ranks, head):
    groups = np.digitize(train.user_counts[split.user_rows], (6, 11))
    labels = {"watch": split.watch, "deep": split.deep}
    scores = {label: np.full((len(ranks), 2), np.nan) for label in labels}
    outside_head = np.zeros((len(ranks), 2))
    tail_hits = 0
    for index, (row, rank) in enumerate(zip(split.user_rows, ranks, strict=True)):
        seen = set(history(train, row).tolist())
        for label, truth in labels.items():
            positives = set(train.item_ids[list(truth[index] - seen)].tolist())
            if not positives:
                continue
            scores[label][index] = user_metrics(rank, positives)
            if label == "watch":
                filtered = [movie if movie not in head else None for movie in rank]
                outside_head[index] = user_metrics(filtered, positives)
                tail_hits += sum(movie in positives for movie in filtered)

    summary = {}
    for index, name in enumerate(("all", "3-5", "6-10", "11+")):
        summary[name] = {}
        for label, values in scores.items():
            mask = np.isfinite(values[:, 0])
            if index:
                mask &= groups == index - 1
            recall, ndcg = values[mask].mean(axis=0).tolist() if mask.any() else (None, None)
            summary[name][label] = {"users": int(mask.sum()), "recall_at_10": recall, "ndcg_at_10": ndcg}
    recall_tail, ndcg_tail = outside_head.mean(axis=0).tolist()
    summary["catalog"] = {
        "distinct_recommendations": int(np.unique(ranks).size),
        "share_top100": float(np.isin(ranks, list(head)).mean()),
        "correct_outside_top100": tail_hits,
        "outside_top100_recall_contribution": recall_tail,
        "outside_top100_ndcg_contribution": ndcg_tail,
    }
    return summary, scores["watch"][:, 1]


def paired_interval(candidate, baseline):
    difference = candidate - baseline
    difference = difference[np.isfinite(difference)]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        rows = rng.integers(len(difference), size=(200, len(difference)), dtype=np.int32)
        draws.extend(difference[rows].mean(axis=1))
    return {"difference": float(difference.mean()), "ci_95": np.quantile(draws, (0.025, 0.975)).tolist()}


def mult_vae_repeatability(train, split, head, first_seed_scores, baseline_scores):
    paths = {seed: RESULTS / "mult_vae" / f"seed_{seed}" / "test_top10.npz" for seed in (43, 44)}
    if not all(path.is_file() for path in paths.values()):
        return None
    scores = {42: first_seed_scores}
    for seed, path in paths.items():
        ranks = load_ranks(path, train, split)
        _, scores[seed] = evaluate_predictions(train, split, ranks, head)
    average = np.mean(list(scores.values()), axis=0)
    return {
        "test_ndcg_at_10_by_seed": {seed: float(np.nanmean(values)) for seed, values in scores.items()},
        "mean_test_ndcg_at_10": float(np.nanmean(average)),
        "mean_paired_ndcg_vs_itemknn": paired_interval(average, baseline_scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=CANDIDATES, default=None,
                        help="Model folders to score in addition to the saved baseline artifacts")
    args = parser.parse_args()
    requested = args.models if args.models is not None else CANDIDATES
    train, splits, counts = read_kion(DATA)
    audit = json.loads((RESULTS / "lightgcn_diagnosis/audit.json").read_text(encoding="utf-8"))
    if counts != audit["counts"]:
        raise ValueError("Kion dimensions differ from the saved benchmark")
    with DATA.open("rb") as dataset:
        data_hash = hashlib.file_digest(dataset, "sha256").hexdigest()
    if data_hash != audit["dataset_sha256"]:
        raise ValueError("Kion data checksum differs from the benchmark input")
    ranks = reference_ranks(train, splits, audit)
    head = set(train.item_ids[np.argsort(-train.item_counts, kind="stable")[:100]].tolist())
    result = {"counts": counts, "dataset_sha256": data_hash, "cohort_sha256": audit["cohort_sha256"],
              "dates": {"train_end": TRAIN_END, "validation_end": VALIDATION_END, "test_start": TEST_START},
              "selection_metric": "validation watch NDCG@10", "previous_lightgcn_ndcg_at_10": {}, "splits": {}}
    test_ndcg = {}
    for name, split in splits.items():
        summaries = {}
        reference = {}
        for model, ranking in ranks[name].items():
            summaries[model], reference[model] = evaluate_predictions(train, split, ranking, head)
        result["previous_lightgcn_ndcg_at_10"][name] = summaries["lightgcn"]["all"]["watch"]["ndcg_at_10"]
        expected = audit["measurements"][name]["itemknn"]["all"]["watch"]["ndcg_at_10"]
        np.testing.assert_allclose(summaries["itemknn"]["all"]["watch"]["ndcg_at_10"], expected, rtol=0, atol=1e-12)
        for model in requested:
            path = RESULTS / MODEL_FOLDERS[model] / f"{name}_top10.npz"
            summaries[model], reference[model] = evaluate_predictions(train, split, load_ranks(path, train, split), head)
        for model, summary in summaries.items():
            if model != "itemknn":
                summary["paired_ndcg_vs_itemknn"] = paired_interval(reference[model], reference["itemknn"])
            print(f"{name:10} {model:10} NDCG@10={summary['all']['watch']['ndcg_at_10']:.6f}", flush=True)
        result["splits"][name] = summaries
        if name == "test":
            test_ndcg = reference
    result["validation_order"] = sorted(
        result["splits"]["validation"],
        key=lambda model: -result["splits"]["validation"][model]["all"]["watch"]["ndcg_at_10"],
    )
    candidate_order = [model for model in result["validation_order"] if model in CANDIDATES]
    if len(candidate_order) > 1:
        first, second = candidate_order[:2]
        result["validation_candidate_leaders_on_test"] = {
            "first": first, "second": second, **paired_interval(test_ndcg[first], test_ndcg[second]),
        }
    if "mult_vae" in test_ndcg:
        repeatability = mult_vae_repeatability(train, splits["test"], head, test_ndcg["mult_vae"], test_ndcg["itemknn"])
        if repeatability is not None:
            result["mult_vae_repeatability"] = repeatability
    temporary = BENCHMARK.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(BENCHMARK)
    print(f"Saved {BENCHMARK}", flush=True)


if __name__ == "__main__":
    main()
