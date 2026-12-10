"""Reproducible offline comparison on the public Kion film subset.

Run: python prototype-kion/evaluate.py
Requires NumPy, pandas and SciPy. The graph-path score corresponds to
User--WATCHED-->Movie--IN_GENRE-->Genre<--IN_GENRE--Movie.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from itemknn import ItemKNN, KNNConfig, fit_itemknn
from ranking_core import rank_items


ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "kion-learning" / "data_en.zip"
OUT = Path(__file__).resolve().parent / "results"
TRAIN_END = "2021-08-04"
VAL_END = "2021-08-14"
SEED = 42
MAX_USERS = 3000
K = 10
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
GENRE_ALPHAS = (0.05, 0.10, *ALPHAS[1:])
KNN_CONFIGS = tuple(KNNConfig(neighbors, shrink) for shrink in (0, 100) for neighbors in (40, 120))
MIN_CO_WATCH = 2
DEEP_THRESHOLD = 50
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
IDEAL_DCG = np.concatenate(([0.0], DISCOUNTS.cumsum()))
REGRESSION_TOLERANCE = 1e-10


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(ZIP) as z:
        with z.open("data_en/interactions.csv") as f:
            events = pd.read_csv(
                f,
                usecols=["user_id", "item_id", "last_watch_dt", "watched_pct"],
                dtype={"user_id": "int32", "item_id": "int32", "watched_pct": "float32"},
                parse_dates=["last_watch_dt"],
            )
        with z.open("data_en/items_en.csv") as f:
            items = pd.read_csv(
                f,
                usecols=["item_id", "content_type", "title", "genres"],
            )
    items = items.loc[items.content_type.eq("film")].drop_duplicates("item_id")
    events = events.loc[events.item_id.isin(items.item_id)].reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(events.last_watch_dt):
        raise ValueError("Unexpected date format in last_watch_dt")
    events["watched_pct"] = events.watched_pct.fillna(0).clip(0, 100)
    assert not events.duplicated(["user_id", "item_id"]).any()
    return events, items


def build_catalog(train: pd.DataFrame, items: pd.DataFrame):
    counts = train.groupby("item_id").size().sort_index()
    item_ids = counts.index.to_numpy(dtype=np.int64)
    popularity = np.log1p(counts.to_numpy(dtype=np.float32))
    popularity /= popularity.max()
    metadata = items.set_index("item_id").reindex(item_ids)
    genre_lists = [
        [part.strip().lower() for part in str(value).split(",") if part.strip()]
        if pd.notna(value) else []
        for value in metadata.genres
    ]
    genres = sorted({g for row in genre_lists for g in row})
    genre_to_col = {g: i for i, g in enumerate(genres)}
    movie_genres = np.zeros((len(item_ids), len(genres)), dtype=np.float32)
    for row, gs in enumerate(genre_lists):
        for g in gs:
            movie_genres[row, genre_to_col[g]] = 1.0
    movie_genres /= np.maximum(movie_genres.sum(axis=1, keepdims=True), 1)
    item_to_row = {int(item): i for i, item in enumerate(item_ids)}
    return item_ids, popularity, movie_genres, item_to_row, genres


def cohort(train: pd.DataFrame, future: pd.DataFrame, catalog: set[int]) -> tuple[np.ndarray, pd.DataFrame]:
    train_count = train.groupby("user_id").size()
    eligible = set(train_count.index[train_count.ge(3)].to_numpy())
    known_future = future.loc[future.item_id.isin(catalog) & future.user_id.isin(eligible)].copy()
    users = np.sort(known_future.user_id.unique())
    if len(users) > MAX_USERS:
        users = np.sort(np.random.default_rng(SEED).choice(users, size=MAX_USERS, replace=False))
    return users, known_future.loc[known_future.user_id.isin(users)]


@dataclass(frozen=True)
class ActivityCohort:
    users: np.ndarray
    future: pd.DataFrame
    eligible_users: int


def activity_cohorts(
    train: pd.DataFrame, future: pd.DataFrame, catalog: set[int]
) -> dict[str, ActivityCohort]:
    """Sample up to MAX_USERS per activity group from users with warm targets.

    Kion has a single record per user/item pair, so warm future targets do not
    overlap train histories. Reinitializing the RNG per group reproduces the
    legacy sample for the 3+ group.
    """
    train_counts = train.groupby("user_id").size()
    warm_future = future.loc[future.item_id.isin(catalog)]
    future_users = np.sort(warm_future.user_id.unique())
    counts = train_counts.reindex(future_users, fill_value=0).to_numpy()
    groups = {}
    for label, mask in (("0", counts == 0), ("1-2", (counts >= 1) & (counts <= 2)), ("3+", counts >= 3)):
        eligible = future_users[mask]
        users = eligible
        if len(eligible) > MAX_USERS:
            users = np.sort(np.random.default_rng(SEED).choice(eligible, size=MAX_USERS, replace=False))
        groups[label] = ActivityCohort(users, warm_future.loc[warm_future.user_id.isin(users)], len(eligible))
    return groups


def user_profiles(
    train: pd.DataFrame,
    users: np.ndarray,
    movie_genres: np.ndarray,
    item_to_row: dict[int, int],
    *,
    weighted: bool = True,
) -> tuple[np.ndarray, dict[int, set[int]]]:
    selected = train.loc[train.user_id.isin(users)]
    user_to_row = {int(user): i for i, user in enumerate(users)}
    profiles = np.zeros((len(users), movie_genres.shape[1]), dtype=np.float32)
    seen: dict[int, set[int]] = {int(user): set() for user in users}
    for row in selected.itertuples(index=False):
        u = int(row.user_id)
        m = item_to_row[int(row.item_id)]
        weight = (0.2 + 0.8 * float(row.watched_pct) / 100.0) if weighted else 1.0
        profiles[user_to_row[u]] += weight * movie_genres[m]
        seen[u].add(m)
    profiles /= np.maximum(profiles.sum(axis=1, keepdims=True), 1)
    return profiles, seen


def evaluate_one(
    alpha: float,
    users: np.ndarray,
    future: pd.DataFrame,
    profiles: np.ndarray,
    seen: dict[int, set[int]],
    popularity: np.ndarray,
    movie_genres: np.ndarray,
    item_to_row: dict[int, int],
    item_ids: np.ndarray,
) -> dict:
    truth_watch: dict[int, set[int]] = {int(u): set() for u in users}
    truth_deep: dict[int, set[int]] = {int(u): set() for u in users}
    for row in future.itertuples(index=False):
        u, m = int(row.user_id), item_to_row[int(row.item_id)]
        truth_watch[u].add(m)
        if float(row.watched_pct) >= 50:
            truth_deep[u].add(m)

    sums = {"watch": [0.0, 0.0, 0], "deep": [0.0, 0.0, 0]}
    examples = []
    for start in range(0, len(users), 128):
        stop = min(start + 128, len(users))
        score = alpha * (profiles[start:stop] @ movie_genres.T)
        score += (1 - alpha) * popularity[None, :]
        for local, user in enumerate(users[start:stop]):
            u = int(user)
            score[local, list(seen[u])] = -np.inf
            top = np.argpartition(score[local], -K)[-K:]
            top = top[np.argsort(score[local, top])[::-1]]
            if len(examples) < 3:
                examples.append({"user_id": u, "recommended_item_ids": [int(x) for x in item_ids[top]]})
            for key, truth in (("watch", truth_watch[u]), ("deep", truth_deep[u])):
                positives = truth - seen[u]
                if not positives:
                    continue
                hits = [int(m in positives) for m in top]
                recall = sum(hits) / len(positives)
                dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
                ideal = sum(1 / math.log2(rank + 2) for rank in range(min(K, len(positives))))
                sums[key][0] += recall
                sums[key][1] += dcg / ideal
                sums[key][2] += 1
    output = {}
    for key, (recall, ndcg, n) in sums.items():
        output[key] = {"users": n, "recall_at_10": recall / n if n else None,
                       "ndcg_at_10": ndcg / n if n else None}
    output["examples"] = examples
    return output


def legacy_regression(train, validation, test, item_ids, popularity, movie_genres, item_to_row):
    """Re-run the original cohort and exact ranking implementation."""
    reference = json.loads((OUT / "evaluation.json").read_text(encoding="utf-8"))
    catalog = set(map(int, item_ids))
    checks = {}
    result = {"validation": {}, "test": {}}
    for name, future in (("validation", validation), ("test", test)):
        users, future = cohort(train, future, catalog)
        profiles, seen = user_profiles(train, users, movie_genres, item_to_row)
        checks[f"{name}_sampled_users"] = len(users) == reference["counts"][f"{name}_sampled_users"]
        checks[f"{name}_sampled_future_interactions"] = (
            len(future) == reference["counts"][f"{name}_sampled_future_interactions"]
        )
        choices = (
            [(str(alpha), alpha) for alpha in ALPHAS]
            if name == "validation" else [("popularity", 0.0), ("graph_genre", best_alpha)]
        )
        for method, alpha in choices:
            result[name][method] = evaluate_one(
                alpha, users, future, profiles, seen, popularity, movie_genres, item_to_row, item_ids
            )
        if name == "validation":
            best_alpha = max(ALPHAS, key=lambda alpha: result[name][str(alpha)]["watch"]["ndcg_at_10"])
    checks["selected_alpha"] = best_alpha == reference["selected_alpha"]
    checks["catalog_size"] = item_ids.size == reference["protocol"]["candidate_items"]
    deltas = []
    for name, methods in result.items():
        for method, metrics in methods.items():
            expected = reference[name][method]
            for target in ("watch", "deep"):
                checks[f"{name}/{method}/{target}/users"] = metrics[target]["users"] == expected[target]["users"]
                for metric in ("recall_at_10", "ndcg_at_10"):
                    deltas.append(abs(metrics[target][metric] - expected[target][metric]))
    return {
        **result,
        "reference": "evaluation.json",
        "selected_alpha": best_alpha,
        "tolerance": REGRESSION_TOLERANCE,
        "max_absolute_metric_delta": max(deltas),
        "failed_count_or_alpha_checks": [check for check, passes in checks.items() if not passes],
        "passed": all(checks.values()) and max(deltas) <= REGRESSION_TOLERANCE,
    }


@dataclass(frozen=True)
class PreparedGroup:
    users: np.ndarray
    seen: list[set[int]]
    watch: list[set[int]]
    deep: list[set[int]]
    uniform: np.ndarray
    weighted: np.ndarray


def prepare_group(train, cohort, item_ids, movie_genres, item_to_row) -> PreparedGroup:
    users = cohort.users
    uniform, _ = user_profiles(train, users, movie_genres, item_to_row, weighted=False)
    weighted, seen_rows = user_profiles(train, users, movie_genres, item_to_row)
    seen = [{int(item_ids[row]) for row in seen_rows[int(user)]} for user in users]
    watch_by_user = cohort.future.groupby("user_id").item_id.agg(set)
    deep_by_user = cohort.future.loc[cohort.future.watched_pct.ge(DEEP_THRESHOLD)].groupby("user_id").item_id.agg(set)
    watch = [watch_by_user.get(user, set()) - history for user, history in zip(users, seen)]
    deep = [deep_by_user.get(user, set()) - history for user, history in zip(users, seen)]
    return PreparedGroup(users, seen, watch, deep, uniform, weighted)


def popularity_rankings(group, item_ids, popularity):
    cold_ranking = rank_items(item_ids, popularity, limit=K)
    return [
        rank_items(item_ids, popularity, exclude=history, limit=K) if history else cold_ranking
        for history in group.seen
    ]


def genre_rankings(group, profiles, item_ids, popularity, movie_genres, alphas, popular):
    rankings = {alpha: [] for alpha in alphas}
    for start in range(0, len(group.users), 128):
        affinity = profiles[start : start + 128] @ movie_genres.T
        for alpha, predictions in rankings.items():
            scores = alpha * affinity + (1 - alpha) * popularity
            for local, row_scores in enumerate(scores):
                index = start + local
                history = group.seen[index]
                predictions.append(
                    rank_items(item_ids, row_scores, exclude=history, limit=K, tie_break=popularity)
                    if alpha and history else popular[index]
                )
    return rankings


def knn_rankings(group, model, popularity, popular):
    rankings = []
    for history, fallback in zip(group.seen, popular):
        if history:
            scores = model.score_history(history)
            rankings.append(rank_items(model.item_ids, scores, exclude=history, limit=K, tie_break=popularity))
        else:
            rankings.append(fallback)
    return rankings


def user_metrics(prediction, positives):
    hits = np.fromiter((item in positives for item in prediction), dtype=bool)
    return (
        float(hits.sum() / len(positives)),
        float(hits @ DISCOUNTS[:len(hits)] / IDEAL_DCG[min(K, len(positives))]),
    )


def evaluate_rankings(rankings, group):
    result = {}
    for label, truth in (("watch", group.watch), ("deep", group.deep)):
        scores = [user_metrics(ranking, positives) for ranking, positives in zip(rankings, truth) if positives]
        recall, ndcg = np.mean(scores, axis=0).tolist() if scores else (None, None)
        result[label] = {"users": len(scores), "recall_at_10": recall, "ndcg_at_10": ndcg}
    return result


def summarize_groups(groups):
    pooled = {}
    for label in ("watch", "deep"):
        metrics = [group[label] for group in groups.values() if group[label]["users"]]
        users = sum(group["users"] for group in metrics)
        pooled[label] = {"users": users}
        for key in ("recall_at_10", "ndcg_at_10"):
            pooled[label][key] = sum(group[key] * group["users"] for group in metrics) / users if users else None
    return {"pooled": pooled, "groups": groups}


def cohort_summary(cohort, group):
    return {
        "eligible_users": cohort.eligible_users,
        "sampled_users": len(cohort.users),
        "watch_users": sum(map(bool, group.watch)),
        "deep_users": sum(map(bool, group.deep)),
        "watch_positives": sum(map(len, group.watch)),
        "deep_positives": sum(map(len, group.deep)),
        "sampled_user_ids_sha256": hashlib.sha256(cohort.users.astype("<i8").tobytes()).hexdigest(),
    }


def compare_examples(group, predictions, titles):
    """Return the largest test NDCG gain and loss versus watched_pct genre."""
    baseline = predictions["genre_watched_pct"]
    knn = predictions["itemknn"]
    deltas = [
        (user_metrics(new, truth)[1] - user_metrics(old, truth)[1], index)
        for index, (new, old, truth) in enumerate(zip(knn, baseline, group.watch))
        if truth
    ]
    examples = {}
    if not deltas:
        return examples
    for label, select, sign in (("improved", max, 1), ("worse", min, -1)):
        delta, index = select(deltas, key=lambda pair: pair[0])
        if delta * sign <= 0:
            continue
        watch = group.watch[index]
        deep = group.deep[index]
        variants = {}
        for method, rankings in predictions.items():
            selected = rankings[index].tolist()
            recall, ndcg = user_metrics(selected, watch)
            variants[method] = {
                "recommended_item_ids": selected,
                "watch_hits": [
                    {"rank": rank, "item_id": item, "title": titles.get(item), "watched_pct_gte_50": item in deep}
                    for rank, item in enumerate(selected, 1) if item in watch
                ],
                "recall_at_10": recall,
                "ndcg_at_10": ndcg,
            }
        examples[label] = {
            "user_id": int(group.users[index]),
            "train_watched": len(group.seen[index]),
            "test_watch_item_ids": sorted(watch),
            "test_deep_item_ids": sorted(deep),
            "itemknn_minus_genre_watched_pct_ndcg_at_10": delta,
            "methods": variants,
        }
    return examples


def write_json(path, result):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    print("Loading Kion film interactions", flush=True)
    events, items = load_data()
    train_mask = events.last_watch_dt.le(TRAIN_END)
    validation_mask = events.last_watch_dt.le(VAL_END)
    all_film_interactions = len(events)
    all_film_users = int(events.user_id.nunique())
    train = events.loc[train_mask]
    validation = events.loc[~train_mask & validation_mask]
    test = events.loc[~validation_mask]
    del events, train_mask, validation_mask
    assert train.last_watch_dt.max() < validation.last_watch_dt.min() < test.last_watch_dt.min()
    item_ids, popularity, movie_genres, item_to_row, genres = build_catalog(train, items)
    catalog = set(map(int, item_ids))
    regression = legacy_regression(train, validation, test, item_ids, popularity, movie_genres, item_to_row)
    print(
        f"Legacy regression {'PASS' if regression['passed'] else 'FAIL'} "
        f"(max metric delta {regression['max_absolute_metric_delta']:.3g})",
        flush=True,
    )
    print("Fitting ItemKNN configurations on train", flush=True)
    models = fit_itemknn(
        train.user_id.to_numpy(), train.item_id.to_numpy(), item_ids, KNN_CONFIGS, min_co_watch=MIN_CO_WATCH
    )
    validation_scores = {
        "popularity": {},
        "genre_uniform": {alpha: {} for alpha in GENRE_ALPHAS},
        "genre_watched_pct": {alpha: {} for alpha in GENRE_ALPHAS},
        "itemknn": {config: {} for config in KNN_CONFIGS},
    }
    cohorts = {"validation": {}, "test": {}}
    print("Selecting parameters on validation watch NDCG@10", flush=True)
    for label, cohort in activity_cohorts(train, validation, catalog).items():
        group = prepare_group(train, cohort, item_ids, movie_genres, item_to_row)
        cohorts["validation"][label] = cohort_summary(cohort, group)
        popular = popularity_rankings(group, item_ids, popularity)
        validation_scores["popularity"][label] = evaluate_rankings(popular, group)
        for method, profiles in (("genre_uniform", group.uniform), ("genre_watched_pct", group.weighted)):
            for alpha, rankings in genre_rankings(
                group, profiles, item_ids, popularity, movie_genres, GENRE_ALPHAS, popular
            ).items():
                validation_scores[method][alpha][label] = evaluate_rankings(rankings, group)
        for config, model in models.items():
            validation_scores["itemknn"][config][label] = evaluate_rankings(knn_rankings(group, model, popularity, popular), group)
    candidate_summaries = {
        method: {config: summarize_groups(groups) for config, groups in candidates.items()}
        for method, candidates in validation_scores.items() if method != "popularity"
    }
    selected = {
        method: max(candidates, key=lambda config: candidates[config]["pooled"]["watch"]["ndcg_at_10"])
        for method, candidates in candidate_summaries.items()
    }
    knn_config = selected["itemknn"]
    knn = models[knn_config]
    del models, model
    print(f"Selected {selected}", flush=True)
    print("Evaluating selected configurations on test", flush=True)
    test_scores = {method: {} for method in validation_scores}
    examples = {}
    titles = {int(item): str(title) for item, title in zip(items.item_id, items.title) if pd.notna(title)}
    for label, cohort in activity_cohorts(train, test, catalog).items():
        group = prepare_group(train, cohort, item_ids, movie_genres, item_to_row)
        cohorts["test"][label] = cohort_summary(cohort, group)
        popular = popularity_rankings(group, item_ids, popularity)
        predictions = {"popularity": popular}
        for method, profiles in (("genre_uniform", group.uniform), ("genre_watched_pct", group.weighted)):
            alpha = selected[method]
            predictions[method] = genre_rankings(group, profiles, item_ids, popularity, movie_genres, (alpha,), popular)[alpha]
        predictions["itemknn"] = knn_rankings(group, knn, popularity, popular)
        for method, rankings in predictions.items():
            test_scores[method][label] = evaluate_rankings(rankings, group)
        if label != "0":
            examples[label] = compare_examples(group, predictions, titles)

    selected_config = {
        "genre_uniform": {"alpha": selected["genre_uniform"]},
        "genre_watched_pct": {"alpha": selected["genre_watched_pct"]},
        "itemknn": {
            "neighbors_per_seed": knn_config.neighbors,
            "shrink": knn_config.shrink,
            "min_co_watch": MIN_CO_WATCH,
        },
    }
    validation_trials = {
        method: [
            {
                "config": {"neighbors_per_seed": config.neighbors, "shrink": config.shrink, "min_co_watch": MIN_CO_WATCH}
                if method == "itemknn" else {"alpha": config},
                "selected": config == selected[method],
                **summary,
            }
            for config, summary in candidates.items()
        ]
        for method, candidates in candidate_summaries.items()
    }
    result = {
        "dataset": "Kion public data_en.zip; content_type=film",
        "dates": {
            "train_start": train.last_watch_dt.min().date().isoformat(),
            "train_end": TRAIN_END,
            "validation_start": validation.last_watch_dt.min().date().isoformat(),
            "validation_end": VAL_END,
            "test_start": test.last_watch_dt.min().date().isoformat(),
            "test_end": test.last_watch_dt.max().date().isoformat(),
        },
        "protocol": {
            "seed": SEED,
            "max_users_each_group_each_split": MAX_USERS,
            "user_sampling": "Sorted eligible user IDs by group; fresh default_rng(42) per group/split, uniform without replacement",
            "cohort_hash_encoding": "SHA-256 of sorted original user IDs as contiguous little-endian signed 64-bit integers",
            "candidate_items": len(item_ids),
            "ranking": "Full train film catalog, excluding all train watched items of the user; no negative sampling",
            "rank_tie_break": "Higher train popularity, then smaller original item_id",
            "activity_groups": {"0": "No train interactions", "1-2": "One or two train interactions", "3+": "At least three train interactions"},
            "minimum_future_positives_for_eligibility": 1,
            "positive_deep_watched_pct_gte": DEEP_THRESHOLD,
            "metric_aggregation": "Macro-average over sampled users with a positive for the metric's target; pooled uses sample sizes",
            "selection": "Maximize pooled watch NDCG@10 on validation. Ties use grid order. Train stays fixed for test.",
            "genre_alpha_zero": "The popularity control is the alpha=0 trial; the genre baselines tune over strictly positive alpha.",
            "caveat": "last_watch_dt is the latest date per user/item pair, so future labels do not prove a first-time view",
        },
        "counts": {
            "all_film_interactions": all_film_interactions,
            "all_film_users": all_film_users,
            "train_interactions": len(train),
            "train_users": int(train.user_id.nunique()),
            "validation_interactions": len(validation),
            "test_interactions": len(test),
            "train_items": len(item_ids),
            "genre_count": len(genres),
            "test_warm_item_fraction": float(test.item_id.isin(catalog).mean()),
        },
        "scoring": {
            "popularity": "log1p(train film watch count) / max log1p(train film watch count)",
            "genre": "Unit-sum multi-hot film genres. Sum weighted history film vectors, divide by max(1, sum of vector), take dot product with candidate film. Score = alpha * dot + (1-alpha) * popularity.",
            "genre_uniform_history_weight": "1 per watched film",
            "genre_watched_pct_history_weight": "0.2 + 0.8 * watched_pct / 100; missing treated as 0 and clipped to [0,100]",
            "itemknn_similarity": "co_watch / sqrt(watch_count_seed * watch_count_neighbor) * co_watch / (co_watch + shrink). Counts are distinct train users. Drop self and pairs below min_co_watch; keep strongest neighbors per seed, ties by ascending item_id.",
            "itemknn_user_score": "Sum retained directed similarities from distinct watched seed films. Unscored films tie at zero and are ranked by train popularity.",
            "cold_start": "Every method uses the popularity fallback for group 0.",
        },
        "cohorts": cohorts,
        "legacy_regression": regression,
        "selected_config": selected_config,
        "validation": {"popularity": summarize_groups(validation_scores["popularity"]), **validation_trials},
        "test": {method: summarize_groups(groups) for method, groups in test_scores.items()},
        "artifacts": {"neighbors": "itemknn_neighbors.npz", "examples": "itemknn_examples.json"},
    }
    OUT.mkdir(exist_ok=True)
    neighbor_path = OUT / result["artifacts"]["neighbors"]
    knn.save(neighbor_path)
    result["artifacts"]["neighbors_sha256"] = hashlib.sha256(neighbor_path.read_bytes()).hexdigest()
    write_json(
        OUT / result["artifacts"]["examples"],
        {
            "split": "test",
            "baseline": "genre_watched_pct",
            "selection": "Largest positive and negative per-user watch NDCG@10 differences within each sampled warm cohort",
            "groups": examples,
        },
    )
    write_json(OUT / "evaluation_comparison.json", result)
    for method, metrics in result["test"].items():
        print(method, metrics["pooled"])
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
