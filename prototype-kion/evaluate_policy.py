"""Evaluate the fixed activity-based policy from the exported ItemKNN model."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from evaluate import (
    OUT,
    TRAIN_END,
    VAL_END,
    activity_cohorts,
    build_catalog,
    cohort_summary,
    evaluate_rankings,
    genre_rankings,
    knn_rankings,
    load_data,
    popularity_rankings,
    prepare_group,
    summarize_groups,
    write_json,
)
from itemknn import ItemKNN
from ranking_core import method_for_history


GENRE_ALPHA = 0.10


def main() -> None:
    comparison_path = OUT / "evaluation_comparison.json"
    comparison_data = comparison_path.read_bytes()
    comparison = json.loads(comparison_data)
    selected_config = comparison["selected_config"]
    if selected_config["genre_watched_pct"]["alpha"] != GENRE_ALPHA:
        raise ValueError("The comparison must use the policy's fixed genre alpha")
    neighbor_path = OUT / comparison["artifacts"]["neighbors"]
    neighbor_sha256 = hashlib.sha256(neighbor_path.read_bytes()).hexdigest()
    if neighbor_sha256 != comparison["artifacts"]["neighbors_sha256"]:
        raise ValueError("ItemKNN archive does not match the reference comparison")
    knn = ItemKNN.load(neighbor_path)

    events, items = load_data()
    train_mask = events.last_watch_dt.le(TRAIN_END)
    validation_mask = events.last_watch_dt.le(VAL_END)
    train = events.loc[train_mask]
    future = {
        "validation": events.loc[~train_mask & validation_mask],
        "test": events.loc[~validation_mask],
    }
    del events, train_mask, validation_mask
    item_ids, popularity, movie_genres, item_to_row, _ = build_catalog(train, items)
    if not np.array_equal(item_ids, knn.item_ids):
        raise ValueError("ItemKNN and the train catalog use different item IDs")
    catalog = set(map(int, item_ids))
    routes = {}
    summaries = {}
    cohorts = {}
    for split, targets in future.items():
        print(f"Scoring {split}", flush=True)
        cohort_stats = {}
        policy_scores = {}
        popularity_scores = {}
        for label, cohort in activity_cohorts(train, targets, catalog).items():
            group = prepare_group(train, cohort, item_ids, movie_genres, item_to_row)
            cohort_stats[label] = cohort_summary(cohort, group)
            if cohort_stats[label] != comparison["cohorts"][split][label]:
                raise ValueError(f"{split}/{label} does not match the reference cohort")
            methods = {method_for_history(len(history)) for history in group.seen}
            if len(methods) != 1:
                raise ValueError(f"{split}/{label} must have one policy route")
            method = methods.pop()
            if routes.setdefault(label, method) != method:
                raise ValueError(f"{label} has different routes in validation and test")

            popular = popularity_rankings(group, item_ids, popularity)
            popularity_scores[label] = evaluate_rankings(popular, group)
            if method == "itemknn":
                predictions = knn_rankings(group, knn, popularity, popular)
            elif method == "genre_watched_pct":
                predictions = genre_rankings(
                    group, group.weighted, item_ids, popularity, movie_genres, (GENRE_ALPHA,), popular
                )[GENRE_ALPHA]
            else:
                predictions = popular
            policy_scores[label] = evaluate_rankings(predictions, group)
        cohorts[split] = cohort_stats
        summaries[split] = {"policy": summarize_groups(policy_scores), "popularity": summarize_groups(popularity_scores)}

    validation_reference = {
        method: (next(trial for trial in scores if trial["selected"]) if isinstance(scores, list) else scores)
        for method, scores in comparison["validation"].items()
    }
    path = OUT / "evaluation_policy.json"
    write_json(path, {
        "dataset": comparison["dataset"],
        "dates": comparison["dates"],
        "protocol": {
            **comparison["protocol"],
            "selection": "Fixed policy chosen by validation watch NDCG@10 within each warm group among the comparison's selected configurations. The zero-history group always uses popularity.",
        },
        "policy": routes,
        "config": {method: selected_config[method] for method in routes.values() if method in selected_config},
        "cohorts": cohorts,
        "validation_watch_ndcg_at_10_by_method": {
            label: {
                method: scores["groups"][label]["watch"]["ndcg_at_10"]
                for method, scores in validation_reference.items()
            }
            for label in routes
        },
        **summaries,
        "sources": {
            "comparison": comparison_path.name,
            "comparison_sha256": hashlib.sha256(comparison_data).hexdigest(),
            "itemknn_neighbors": neighbor_path.name,
            "itemknn_neighbors_sha256": neighbor_sha256,
        },
    })
    for method, summary in summaries["test"].items():
        print(method, summary["pooled"])
    print("Saved", path)


if __name__ == "__main__":
    main()
