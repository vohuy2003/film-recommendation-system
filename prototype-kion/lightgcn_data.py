"""Kion film input and the original offline ranking protocol."""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


TRAIN_END = "2021-08-04"
VALIDATION_END = "2021-08-14"
TEST_START = "2021-08-15"
COHORT_SEED = 42
MAX_USERS = 3000
MIN_TRAIN_INTERACTIONS = 3
DEEP_MIN_PCT = 50
K = 10


@dataclass
class TrainData:
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_rows: np.ndarray
    item_rows: np.ndarray
    user_counts: np.ndarray
    item_counts: np.ndarray
    user_indptr: np.ndarray


@dataclass
class EvalSplit:
    user_rows: np.ndarray
    watch: list[set[int]]
    deep: list[set[int]]
    future_interactions: int


def read_kion(path: Path) -> tuple[TrainData, dict[str, EvalSplit], dict]:
    train_parts = []
    future_parts = {"validation": [], "test": []}
    with zipfile.ZipFile(path) as archive:
        with archive.open("data_en/items_en.csv") as source:
            items = pd.read_csv(source, usecols=["item_id", "content_type"])
        films = items.loc[items.content_type.eq("film"), "item_id"].unique()
        with archive.open("data_en/interactions.csv") as source:
            events = pd.read_csv(
                source,
                usecols=["user_id", "item_id", "last_watch_dt", "watched_pct"],
                dtype={"user_id": np.int32, "item_id": np.int32, "watched_pct": np.float32},
                parse_dates=["last_watch_dt"],
                chunksize=250_000,
            )
            for chunk in events:
                chunk = chunk.loc[chunk.item_id.isin(films)]
                dates = chunk.last_watch_dt
                if not pd.api.types.is_datetime64_any_dtype(dates) or dates.isna().any():
                    raise ValueError("Kion last_watch_dt must contain valid dates.")
                train_mask = dates.lt("2021-08-05")
                test_mask = dates.ge(TEST_START)
                train_parts.append(chunk.loc[train_mask, ["user_id", "item_id"]].to_numpy())
                for name, mask in (("validation", ~(train_mask | test_mask)), ("test", test_mask)):
                    future = chunk.loc[mask, ["user_id", "item_id", "watched_pct"]]
                    if not future.empty:
                        future_parts[name].append(future)

    edges = np.concatenate(train_parts)
    del train_parts
    if not len(edges):
        raise ValueError("No film interactions in the training window.")
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    if np.any(np.all(edges[1:] == edges[:-1], axis=1)):
        raise ValueError("Duplicate user-film pairs in Kion training data.")
    user_ids, user_counts = np.unique(edges[:, 0], return_counts=True)
    item_ids = np.unique(edges[:, 1])
    user_rows = np.repeat(np.arange(len(user_ids), dtype=np.int32), user_counts)
    item_rows = np.searchsorted(item_ids, edges[:, 1]).astype(np.int32)
    item_counts = np.bincount(item_rows, minlength=len(item_ids))
    user_indptr = np.concatenate(([0], np.cumsum(user_counts))).astype(np.int32)
    train = TrainData(user_ids.astype(np.int64), item_ids.astype(np.int64), user_rows,
                      item_rows, user_counts, item_counts, user_indptr)

    counts = {
        "train_users": len(user_ids),
        "train_items": len(item_ids),
        "train_interactions": len(edges),
    }
    del edges
    splits = {}
    for name, parts in future_parts.items():
        if not parts:
            raise ValueError(f"No film interactions in {name}.")
        future = pd.concat(parts, ignore_index=True)
        splits[name] = prepare_split(train, future)
        counts[f"{name}_interactions"] = len(future)
    return train, splits, counts


def prepare_split(train: TrainData, future: pd.DataFrame) -> EvalSplit:
    eligible_ids = train.user_ids[train.user_counts >= MIN_TRAIN_INTERACTIONS]
    known = future.loc[future.item_id.isin(train.item_ids) & future.user_id.isin(eligible_ids)]
    users = np.sort(known.user_id.unique())
    if len(users) > MAX_USERS:
        users = np.sort(np.random.default_rng(COHORT_SEED).choice(users, MAX_USERS, replace=False))
    if not len(users):
        raise ValueError("No warm-catalog evaluation users with enough training interactions.")
    selected = known.loc[known.user_id.isin(users)]
    positions = np.searchsorted(users, selected.user_id.to_numpy())
    items = np.searchsorted(train.item_ids, selected.item_id.to_numpy())
    deep_mask = selected.watched_pct.to_numpy() >= DEEP_MIN_PCT
    watch = [set() for _ in users]
    deep = [set() for _ in users]
    for position, movie, is_deep in zip(positions, items, deep_mask):
        watch[position].add(int(movie))
        if is_deep:
            deep[position].add(int(movie))
    return EvalSplit(np.searchsorted(train.user_ids, users), watch, deep, len(selected))


def evaluate_ranking(
    train: TrainData,
    split: EvalSplit,
    score_users: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
) -> dict:
    discounts = [1 / math.log2(rank + 2) for rank in range(K)]
    ideals = [sum(discounts[:count]) for count in range(K + 1)]
    sums = {"watch": [0.0, 0.0, 0], "deep": [0.0, 0.0, 0]}
    examples = []
    for start in range(0, len(split.user_rows), batch_size):
        batch = split.user_rows[start:start + batch_size]
        scores = score_users(batch)
        for local, user in enumerate(batch):
            seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
            row = scores[local]
            row[seen] = -np.inf
            top_count = min(K, len(row) - len(seen))
            if top_count:
                top = np.argpartition(row, -top_count)[-top_count:]
                top = top[np.argsort(row[top])[::-1]]
            else:
                top = np.empty(0, dtype=np.int64)
            if len(examples) < 3:
                examples.append({
                    "user_id": int(train.user_ids[user]),
                    "recommended_item_ids": train.item_ids[top].tolist(),
                })
            position = start + local
            seen_items = set(seen.tolist())
            for label, truth in (("watch", split.watch), ("deep", split.deep)):
                positives = truth[position] - seen_items
                if positives:
                    hits = [int(movie in positives) for movie in top]
                    sums[label][0] += sum(hits) / len(positives)
                    sums[label][1] += sum(hit / math.log2(rank + 2)
                                          for rank, hit in enumerate(hits)) / ideals[min(K, len(positives))]
                    sums[label][2] += 1
    metrics = {
        label: {
            "users": users,
            "recall_at_10": recall / users if users else None,
            "ndcg_at_10": ndcg / users if users else None,
        }
        for label, (recall, ndcg, users) in sums.items()
    }
    return {**metrics, "examples": examples}
