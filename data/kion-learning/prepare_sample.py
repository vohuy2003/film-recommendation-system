"""Create a reproducible, film-only Kion sample for learning graph queries."""
from pathlib import Path
from random import Random
import json
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data_en.zip"
SAMPLE_USERS = 500
MIN_FILM_INTERACTIONS = 5
SEED = 42

with zipfile.ZipFile(ARCHIVE) as archive:
    items = pd.read_csv(archive.open("data_en/items_en.csv"), low_memory=False)
    interactions = pd.read_csv(archive.open("data_en/interactions.csv"))

film_items = items.loc[items["content_type"].eq("film")].copy()
film_ids = set(film_items["item_id"])
film_interactions = interactions.loc[interactions["item_id"].isin(film_ids)].copy()
counts = film_interactions.groupby("user_id").size()
eligible_users = sorted(counts[counts >= MIN_FILM_INTERACTIONS].index.tolist())
if len(eligible_users) < SAMPLE_USERS:
    raise RuntimeError("Not enough users with the required film history")
selected_users = set(Random(SEED).sample(eligible_users, SAMPLE_USERS))
sample = film_interactions.loc[film_interactions["user_id"].isin(selected_users)].copy()
sample = sample.sort_values(["user_id", "last_watch_dt", "item_id"])
selected_films = film_items.loc[film_items["item_id"].isin(sample["item_id"].unique())].copy()
selected_films = selected_films[["item_id", "title", "title_orig", "release_year", "genres", "directors_translated", "actors_translated"]]
selected_films = selected_films.sort_values("item_id")

assert sample["user_id"].nunique() == SAMPLE_USERS
assert sample["item_id"].nunique() == len(selected_films)
assert not sample[["user_id", "item_id"]].isna().any().any()
assert not sample.duplicated(["user_id", "item_id"]).any()
assert set(sample["item_id"]) == set(selected_films["item_id"])

sample.to_csv(ROOT / "sample_interactions.csv", index=False)
selected_films.to_csv(ROOT / "sample_films.csv", index=False)
manifest = {
    "source": "https://github.com/irsafilo/KION_DATASET/blob/main/data_en.zip",
    "selection": "film only; 500 random users among users with at least 5 film interactions; retain all their film interactions",
    "seed": SEED,
    "users": int(sample["user_id"].nunique()),
    "films": int(sample["item_id"].nunique()),
    "interactions": int(len(sample)),
    "date_min": str(sample["last_watch_dt"].min()),
    "date_max": str(sample["last_watch_dt"].max()),
    "shared_films": int((sample.groupby("item_id").size() >= 2).sum()),
    "interactions_on_shared_films": int(sample.groupby("item_id").size().loc[lambda x: x >= 2].sum()),
}
(ROOT / "sample_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2, ensure_ascii=False))
