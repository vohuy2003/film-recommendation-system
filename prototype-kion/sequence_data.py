"""Time-ordered Kion FILM sequences for eSASRec (RecTools), aligned with the Mult-VAE protocol.

Films only (items_en.content_type == "film"); series never enter the data, not even as input.
Cutoffs:
    selection: train = film events before 2021-08-05, validation = [2021-08-05, 2021-08-15)
    final:     train = film events before 2021-08-15 (train+validation)
Test-period events (>= 2021-08-15) are never part of any training frame built here.

Sequence order: each user's films are sorted by last_watch_dt with a STABLE sort; ties (same day)
keep the original row order of interactions.csv. A per-row offset of k seconds (k = position in the
user's sequence) is added to the date so RecTools, which sorts by datetime, keeps exactly that order.

Cohorts and catalogs come from the project's own code (lightgcn_data.read_kion / prepare_split and
mult_vae_trainval.read_trainval), so ranking and metrics are directly comparable with Mult-VAE.

Usage (prints counts):
    python -B prototype-kion/sequence_data.py [--cutoff selection|final]
"""

from __future__ import annotations

import argparse
import hashlib
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import lightgcn_data
from lightgcn_data import TEST_START, EvalSplit, TrainData, prepare_split, read_kion

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "kion-learning" / "data_en.zip"
CUTOFFS = {"selection": "2021-08-05", "final": TEST_START}
EXPECTED_ITEMS = {"selection": 11_531, "final": 11_718}
EXPECTED_FULL_VALIDATION_USERS = 66_747  # approximate expectation from the design doc
POP_DAYS = 7


@dataclass
class SequenceData:
    name: str
    cutoff: pd.Timestamp
    events: pd.DataFrame            # train events: user_id, item_id, datetime (with offsets), row, last_watch_dt
    train: TrainData                # Mult-VAE TrainData for the same cutoff (catalog, seen, item_counts)
    pop7: np.ndarray                # views in the POP_DAYS days before cutoff, aligned to train.item_ids
    cohorts: dict[str, EvalSplit] = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    dataset: object = None          # rectools Dataset (built lazily by build_dataset)


def read_films(path: Path = DATA) -> pd.DataFrame:
    """All film interactions with their original 0-based row index in interactions.csv."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("data_en/items_en.csv") as source:
            items = pd.read_csv(source, usecols=["item_id", "content_type"])
        films = items.loc[items.content_type.eq("film"), "item_id"].unique()
        parts = []
        with archive.open("data_en/interactions.csv") as source:
            for chunk in pd.read_csv(source, usecols=["user_id", "item_id", "last_watch_dt", "watched_pct"],
                                     dtype={"user_id": np.int32, "item_id": np.int32, "watched_pct": np.float32},
                                     parse_dates=["last_watch_dt"], chunksize=500_000):
                chunk = chunk.loc[chunk.item_id.isin(films)].copy()
                chunk["row"] = chunk.index.to_numpy(dtype=np.int64)
                parts.append(chunk)
    frame = pd.concat(parts, ignore_index=True)
    if not pd.api.types.is_datetime64_any_dtype(frame.last_watch_dt) or frame.last_watch_dt.isna().any():
        raise ValueError("Kion last_watch_dt must contain valid dates.")
    if not frame.row.is_monotonic_increasing:
        raise ValueError("Row index must follow interactions.csv order.")
    return frame


def order_sequences(train_events: pd.DataFrame) -> pd.DataFrame:
    """Stable per-user time order, ties by original row, then +k seconds so the order is unique."""
    ordered = train_events.sort_values(["user_id", "last_watch_dt", "row"], kind="stable").reset_index(drop=True)
    position = ordered.groupby("user_id", sort=False).cumcount().to_numpy()
    if position.max() >= 86_400:
        raise ValueError("A user sequence is too long for per-second offsets within one day.")
    ordered["datetime"] = ordered.last_watch_dt + pd.to_timedelta(position, unit="s")
    # Strictly increasing datetime inside every user sequence.
    same_user = ordered.user_id.to_numpy()[1:] == ordered.user_id.to_numpy()[:-1]
    assert (ordered.datetime.to_numpy()[1:][same_user] > ordered.datetime.to_numpy()[:-1][same_user]).all()
    return ordered


def full_cohort(train: TrainData, future: pd.DataFrame) -> EvalSplit:
    """prepare_split without the 3,000-user sample: every eligible user."""
    saved = lightgcn_data.MAX_USERS
    lightgcn_data.MAX_USERS = np.iinfo(np.int64).max
    try:
        return prepare_split(train, future)
    finally:
        lightgcn_data.MAX_USERS = saved


def cohort_hash(train: TrainData, split: EvalSplit) -> str:
    ids = train.user_ids[split.user_rows].astype("<i8", copy=False)
    return hashlib.sha256(ids.tobytes()).hexdigest()


def load(name: str = "selection", frame: pd.DataFrame | None = None, verbose: bool = True) -> SequenceData:
    if name not in CUTOFFS:
        raise ValueError(f"Unknown cutoff {name}")
    started = time.perf_counter()
    cutoff = pd.Timestamp(CUTOFFS[name])
    test_start = pd.Timestamp(TEST_START)
    if cutoff > test_start:
        raise ValueError("Training cutoff may not pass the test start.")
    frame = read_films() if frame is None else frame
    events = order_sequences(frame.loc[frame.last_watch_dt.lt(cutoff)])
    if not events.datetime.max() < cutoff or not events.last_watch_dt.max() < test_start:
        raise AssertionError("Training events reach the cutoff.")
    if events.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-film pairs in the training window.")

    counts = {"cutoff": str(cutoff.date()), "train_events": len(events),
              "train_users": int(events.user_id.nunique()), "train_items": int(events.item_id.nunique()),
              "max_train_datetime": str(events.datetime.max())}
    cohorts: dict[str, EvalSplit] = {}
    if name == "selection":
        train, splits, kion_counts = read_kion(DATA)
        validation_frame = frame.loc[frame.last_watch_dt.ge(cutoff) & frame.last_watch_dt.lt(test_start),
                                     ["user_id", "item_id", "watched_pct"]]
        sampled = prepare_split(train, validation_frame)
        if not (np.array_equal(sampled.user_rows, splits["validation"].user_rows)
                and sampled.watch == splits["validation"].watch):
            raise AssertionError("Re-derived 3,000-user cohort differs from read_kion.")
        cohorts["val3k"] = splits["validation"]
        cohorts["val_full"] = full_cohort(train, validation_frame)
        assert kion_counts["train_interactions"] == len(events)
    else:
        from mult_vae_trainval import read_trainval  # imports torch; only needed for the final cutoff
        train, _test_edges = read_trainval(DATA)
        del _test_edges

    # Catalog / interactions must equal the Mult-VAE ones for this cutoff.
    catalog = np.unique(events.item_id.to_numpy()).astype(np.int64)
    if not np.array_equal(catalog, train.item_ids) or len(catalog) != EXPECTED_ITEMS[name]:
        raise AssertionError(f"Catalog differs from Mult-VAE: {len(catalog)} vs {len(train.item_ids)} "
                             f"(expected {EXPECTED_ITEMS[name]}).")
    pairs = np.sort(events.user_id.to_numpy(np.int64) * 100_000 + events.item_id.to_numpy(np.int64))
    reference = np.sort(train.user_ids[train.user_rows] * 100_000 + train.item_ids[train.item_rows])
    if not np.array_equal(pairs, reference):
        raise AssertionError("Train (user, film) pairs differ from Mult-VAE.")

    recent = events.loc[events.last_watch_dt.ge(cutoff - pd.Timedelta(days=POP_DAYS))]
    pop = recent.item_id.value_counts()
    pop7 = pop.reindex(train.item_ids, fill_value=0).to_numpy(np.int64)
    counts.update({"pop7_window": f"[{(cutoff - pd.Timedelta(days=POP_DAYS)).date()}, {cutoff.date()})",
                   "pop7_events": int(len(recent)), "pop7_nonzero_items": int((pop7 > 0).sum())})
    for key, split in cohorts.items():
        counts[f"{key}_users"] = len(split.user_rows)
        counts[f"{key}_positives"] = int(sum(map(len, split.watch)))
        counts[f"{key}_sha256"] = cohort_hash(train, split)
    counts["load_seconds"] = round(time.perf_counter() - started, 1)
    data = SequenceData(name, cutoff, events, train, pop7, cohorts, counts)
    if verbose:
        for key, value in counts.items():
            print(f"  {key}: {value}", flush=True)
    return data


def build_dataset(data: SequenceData, events: pd.DataFrame | None = None, item_features: bool = False):
    """rectools Dataset with weight=1 and the offset datetimes. Item catalog = Mult-VAE catalog.

    events: optional subset of data.events (e.g. watched_pct filter); then the catalog may shrink.
    item_features: attach static categorical item features (item_feature_frame).
    """
    from rectools import Columns
    from rectools.dataset import Dataset

    subset = events is not None
    events = data.events if events is None else events
    interactions = pd.DataFrame({Columns.User: events.user_id.to_numpy(np.int64),
                                 Columns.Item: events.item_id.to_numpy(np.int64),
                                 Columns.Weight: 1.0,
                                 Columns.Datetime: events.datetime.to_numpy()})
    kwargs = {}
    if item_features:
        features = item_feature_frame(data.train.item_ids)
        features = features.loc[features["id"].isin(interactions[Columns.Item].unique())]
        kwargs = dict(item_features_df=features, cat_item_features=sorted(features.feature.unique()),
                      make_dense_item_features=False)
    dataset = Dataset.construct(interactions, **kwargs)
    external = dataset.item_id_map.external_ids
    if not subset and not np.array_equal(np.sort(external.astype(np.int64)), data.train.item_ids):
        raise AssertionError("RecTools item catalog differs from the Mult-VAE catalog.")
    if not subset and not item_features:
        data.dataset = dataset
    return dataset


def item_feature_frame(catalog: np.ndarray, path: Path = DATA) -> pd.DataFrame:
    """Static categorical metadata for the catalog films (long format: id, feature, value).

    genre (comma split), country (top 30, else 'other'), decade (+ '2020+'), age_rating, for_kids,
    director (only directors with >= 3 catalog films). Every film gets decade/age_rating/for_kids
    (value 'unknown' when missing).
    """
    with zipfile.ZipFile(path) as archive:
        with archive.open("data_en/items_en.csv") as source:
            items = pd.read_csv(source, usecols=["item_id", "content_type", "release_year", "genres", "countries",
                                                 "for_kids", "age_rating", "directors_translated"])
    items = items.loc[items.content_type.eq("film") & items.item_id.isin(catalog)].drop_duplicates("item_id")
    if len(items) != len(catalog):
        raise AssertionError("Missing metadata for some catalog films.")

    def split(column):
        values = items[["item_id", column]].dropna()
        values = values.assign(value=values[column].astype(str).str.split(",")).explode("value")
        values["value"] = values.value.str.strip().str.lower()
        return values.loc[values.value.ne(""), ["item_id", "value"]]

    parts = []
    genre = split("genres")
    parts.append(genre.assign(feature="genre"))
    country = split("countries")
    top = country.value.value_counts().index[:30]
    country["value"] = country.value.where(country.value.isin(top), "other")
    parts.append(country.drop_duplicates().assign(feature="country"))
    year = items.release_year
    decade = np.where(year.isna(), "unknown",
                      np.where(year >= 2020, "2020+", (year // 10 * 10).fillna(0).astype(int).astype(str) + "s"))
    parts.append(pd.DataFrame({"item_id": items.item_id, "value": decade, "feature": "decade"}))
    rating = items.age_rating.map(lambda v: "unknown" if pd.isna(v) else str(int(v)))
    parts.append(pd.DataFrame({"item_id": items.item_id, "value": rating, "feature": "age_rating"}))
    kids = items.for_kids.map(lambda v: "unknown" if pd.isna(v) else str(int(bool(v))))
    parts.append(pd.DataFrame({"item_id": items.item_id, "value": kids, "feature": "for_kids"}))
    director = split("directors_translated")
    counts = director.value.value_counts()
    parts.append(director.loc[director.value.isin(counts.index[counts >= 3])].assign(feature="director"))
    frame = pd.concat(parts, ignore_index=True).rename(columns={"item_id": "id"})
    return frame[["id", "feature", "value"]].drop_duplicates().reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutoff", choices=tuple(CUTOFFS), nargs="+", default=list(CUTOFFS))
    args = parser.parse_args()
    frame = read_films()
    print(f"film interactions: {len(frame)} (dates {frame.last_watch_dt.min().date()} .. "
          f"{frame.last_watch_dt.max().date()})", flush=True)
    for name in args.cutoff:
        print(f"[{name}] cutoff {CUTOFFS[name]}", flush=True)
        data = load(name, frame)
        try:
            dataset = build_dataset(data)
            print(f"  rectools dataset: {dataset.user_id_map.size} users, {dataset.item_id_map.size} items", flush=True)
        except ImportError:
            print("  (rectools not installed in this environment; Dataset not built)", flush=True)


if __name__ == "__main__":
    main()
