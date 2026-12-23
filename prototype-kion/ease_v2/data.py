"""Data for the EASE v2 study: folds (train cutoff + validation window) and cohorts with labels.

Only imports existing project modules; nothing existing is modified.
  fold A: train < 2021-08-05 (= original protocol), validation [2021-08-05, 2021-08-15)
  fold B: train < 2021-07-26,                       validation [2021-07-26, 2021-08-05)
Cohorts: val3k (original 3,000 sampled users, fold A), val_full (every eligible user),
fold B has only the full eligible cohort ("full").
Labels are sets of FILM ids (not rows), minus films already in the user's training history.
Test period (>= 2021-08-15) is never read here except by phase0's reproduction of OLD saved numbers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from lightgcn_data import TEST_START, EvalSplit, TrainData, prepare_split, read_kion  # noqa: E402
from sequence_data import DATA, cohort_hash, full_cohort, read_films  # noqa: E402

OUT = PROTO / "results" / "ease_v2"
FOLDS = {
    "A": {"train_end": "2021-08-05", "val_end": TEST_START},
    "B": {"train_end": "2021-07-26", "val_end": "2021-08-05"},
}


@dataclass
class Cohort:
    name: str
    user_rows: np.ndarray            # rows in fold train.user_ids
    labels: list[set]                # film IDs per user (minus seen)
    sha256: str
    n_positives: int


@dataclass
class Fold:
    name: str
    train: TrainData
    matrix: csr_matrix               # float32 binary, users x items
    cohorts: dict[str, Cohort] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def build_train(frame: pd.DataFrame, cutoff: str) -> TrainData:
    """Same layout as lightgcn_data.read_kion's TrainData for events before `cutoff`."""
    events = frame.loc[frame.last_watch_dt.lt(pd.Timestamp(cutoff)), ["user_id", "item_id"]].to_numpy()
    edges = events[np.lexsort((events[:, 1], events[:, 0]))]
    if np.any(np.all(edges[1:] == edges[:-1], axis=1)):
        raise ValueError("Duplicate user-film pairs in the training window.")
    user_ids, user_counts = np.unique(edges[:, 0], return_counts=True)
    item_ids = np.unique(edges[:, 1])
    user_rows = np.repeat(np.arange(len(user_ids), dtype=np.int32), user_counts)
    item_rows = np.searchsorted(item_ids, edges[:, 1]).astype(np.int32)
    item_counts = np.bincount(item_rows, minlength=len(item_ids))
    user_indptr = np.concatenate(([0], np.cumsum(user_counts))).astype(np.int32)
    return TrainData(user_ids.astype(np.int64), item_ids.astype(np.int64), user_rows, item_rows,
                     user_counts, item_counts, user_indptr)


def to_matrix(train: TrainData) -> csr_matrix:
    return csr_matrix((np.ones(train.item_rows.size, dtype=np.float32), train.item_rows, train.user_indptr),
                      shape=(len(train.user_ids), len(train.item_ids)))


def make_cohort(name: str, train: TrainData, split: EvalSplit) -> Cohort:
    labels = []
    for user, positives in zip(split.user_rows, split.watch, strict=True):
        seen = set(train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]].tolist())
        labels.append(set(train.item_ids[sorted(positives - seen)].tolist()))
    return Cohort(name, split.user_rows, labels, cohort_hash(train, split), int(sum(map(len, labels))))


def load_fold(name: str, frame: pd.DataFrame | None = None) -> Fold:
    frame = read_films() if frame is None else frame
    spec = FOLDS[name]
    train = build_train(frame, spec["train_end"])
    fold = Fold(name, train, to_matrix(train))
    start, end = pd.Timestamp(spec["train_end"]), pd.Timestamp(spec["val_end"])
    future = frame.loc[frame.last_watch_dt.ge(start) & frame.last_watch_dt.lt(end), ["user_id", "item_id", "watched_pct"]]
    full = full_cohort(train, future)
    if name == "A":
        old_train, splits, _ = read_kion(DATA)
        for attr in ("user_ids", "item_ids", "item_rows", "user_indptr", "item_counts"):
            assert np.array_equal(getattr(old_train, attr), getattr(train, attr)), f"fold A train differs: {attr}"
        sampled = prepare_split(train, future)
        assert np.array_equal(sampled.user_rows, splits["validation"].user_rows)
        assert sampled.watch == splits["validation"].watch
        fold.cohorts["val3k"] = make_cohort("val3k", train, splits["validation"])
        fold.cohorts["val_full"] = make_cohort("val_full", train, full)
        del old_train, splits
    else:
        fold.cohorts["full"] = make_cohort("full", train, full)
    fold.info = {"train_end": spec["train_end"], "val_end": spec["val_end"], "train_users": len(train.user_ids),
                 "train_items": len(train.item_ids), "train_interactions": int(train.item_rows.size),
                 **{f"{c.name}_users": len(c.user_rows) for c in fold.cohorts.values()},
                 **{f"{c.name}_positives": c.n_positives for c in fold.cohorts.values()},
                 **{f"{c.name}_sha256": c.sha256 for c in fold.cohorts.values()}}
    return fold
