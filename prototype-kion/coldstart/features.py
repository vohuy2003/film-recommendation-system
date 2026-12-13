"""Film attributes for the graph: cleaning, IDF, sparse film x attribute matrices.

Node types (Neo4j labels in brackets): genre [Genre], country [Country], director [Director],
actor [Actor] (first 5 listed), keyword [Keyword], decade [Decade], age [AgeRating], and optional
collection [Collection] from TMDB.  IDF uses metadata only (all 12,002 films), never interactions,
so it is identical for every phase and leaks nothing about the evaluation window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import CACHE, load_items

TYPES = ("genre", "country", "director", "actor", "keyword", "decade", "age", "collection")
ACTORS_PER_FILM = 5
MAX_DF = {"director": 150, "actor": 150, "keyword": 600}  # drop nodes on too many films (ghost names, artefacts)
MIN_DF = 2                   # a node on one film links nothing

GENRE_MAP = {
    "thrillers": "thriller", "melodramas": "melodrama", "comedies": "comedy", "dramas": "drama",
    "detectives": "detective", "musicals": "musical", "documentaries": "documentary",
    "adventures": "adventure", "sports": "sport", "militants": "action", "militant": "action",
    "fighters": "action", "horrors": "horror", "mystics": "mysticism", "mystical": "mysticism",
    "mystery": "mysticism", "cartoons": "animation", "cartoon": "animation", "animated": "animation",
    "western cartoons": "animation", "russian cartoons": "animation", "western animation": "animation",
    "anime": "anime", "for children": "children", "children's": "children", "children's films": "children",
    "for the youngest": "children", "fairy tales": "fairy tale", "disasters": "disaster",
    "history": "historical", "war": "military", "short films": "short", "short film": "short",
    "short meter": "short", "arthouse": "art house", "comics": "comics", "by comics": "comics",
    "westerns": "western", "about animals": "animals", "animal": "animals", "wildlife": "animals",
    "science fiction": "science fiction", "fiction": "science fiction", "popular science fiction": "science fiction",
    "drama films": "drama", "foreign dramas": "drama", "soviets": "soviet", "soviet films": "soviet",
    "russians": "russian", "screenplay": "screenplays", "silent films": "silent film", "interview": "interviews",
}
# labels that describe the catalogue, not the film
GENRE_DROP = {"films", "movies", "feature films", "feature", "full-length", "film", "popular", "we recommend",
              "no _ genre", "tv series", "tv show", "show", "shows", "18 +", "hbo films", "hbo movies"}
COUNTRY_WORDS = None  # filled lazily from the countries column (used to clean keywords)


def split_list(value) -> list[str]:
    if not isinstance(value, str):
        return []
    return [t.strip().lower() for t in value.split(",") if t.strip()]


def genre_tokens(value) -> list[str]:
    out = []
    for t in split_list(value):
        t = GENRE_MAP.get(t, t)
        if t not in GENRE_DROP and t not in out:
            out.append(t)
    return out


def keyword_tokens(value, title_words: set[str], countries: set[str]) -> list[str]:
    out = []
    for t in split_list(value):
        t = re.sub(r"\s+", " ", t.replace('"', "").strip())
        if not t or re.fullmatch(r"[\d\s'’s-]+", t) or t in countries or t in title_words:
            continue
        if t not in out:
            out.append(t)
    return out


def decade_token(year) -> list[str]:
    if pd.isna(year):
        return []
    year = int(year)
    return ["2020+" if year >= 2020 else ("2010s" if year >= 2010 else f"{year // 10 * 10}s" if year >= 1950 else "pre-1950")]


@dataclass
class AttributeTable:
    film_ids: np.ndarray            # sorted, same order as common.load_items()
    names: np.ndarray               # attribute key "type:value"
    types: np.ndarray               # type index into TYPES per attribute
    df: np.ndarray                  # number of films per attribute
    idf: np.ndarray                 # log(N / df)
    binary: sp.csr_matrix           # films x attributes (0/1)

    def type_mask(self, name: str) -> np.ndarray:
        return self.types == TYPES.index(name)

    def weighted(self, weights: dict, idf_power: float = 1.0) -> sp.csr_matrix:
        """films x attributes with value w_type * idf^p."""
        w = np.array([weights.get(t, 0.0) for t in TYPES], np.float32)[self.types]
        col = (w * np.power(self.idf, idf_power)).astype(np.float32)
        return (self.binary @ sp.diags(col)).tocsr()


def film_tokens(films: pd.DataFrame, collections: pd.DataFrame | None = None) -> dict[str, list[list[str]]]:
    countries = {t for v in films.countries for t in split_list(v)} | {"usa", "ussr", "uk"}
    tokens = {t: [] for t in TYPES}
    coll = {}
    if collections is not None and len(collections):
        coll = dict(zip(collections.item_id, collections.collection_name.astype(str).str.lower()))
    for row in films.itertuples(index=False):
        title_words = {w for w in re.findall(r"[a-zа-я0-9]+", f"{row.title} {row.title_orig}".lower())}
        tokens["genre"].append(genre_tokens(row.genres))
        tokens["country"].append(split_list(row.countries))
        tokens["director"].append(split_list(row.directors_translated))
        tokens["actor"].append(split_list(row.actors_translated)[:ACTORS_PER_FILM])
        tokens["keyword"].append(keyword_tokens(row.keywords, title_words, countries))
        tokens["decade"].append(decade_token(row.release_year))
        tokens["age"].append([] if pd.isna(row.age_rating) else [f"{int(row.age_rating)}+"])
        tokens["collection"].append([coll[row.item_id]] if row.item_id in coll else [])
    return tokens


def build_attributes(collections: pd.DataFrame | None = None, use_cache: bool = True) -> AttributeTable:
    tag = "with_collection" if collections is not None else "base"
    path = CACHE / f"attributes_{tag}.pkl"
    if use_cache and path.exists():
        return pd.read_pickle(path)
    films = load_items()
    tokens = film_tokens(films, collections)
    n = len(films)
    rows, keys = [], []
    for t in TYPES:
        for r, lst in enumerate(tokens[t]):
            for v in lst:
                rows.append(r)
                keys.append(f"{t}:{v}")
    keys = np.array(keys, dtype=object)
    names, inverse = np.unique(keys, return_inverse=True)
    rows = np.array(rows)
    mat = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, inverse)), shape=(n, len(names)))
    mat.data[:] = 1.0
    mat.sum_duplicates()
    mat.data[:] = 1.0
    df = np.asarray((mat > 0).sum(axis=0)).ravel()
    types = np.array([TYPES.index(k.split(":", 1)[0]) for k in names])
    keep = df >= MIN_DF
    for t, cap in MAX_DF.items():
        keep &= ~((types == TYPES.index(t)) & (df > cap))
    mat = mat[:, keep].tocsr()
    table = AttributeTable(films.item_id.to_numpy(np.int64), names[keep], types[keep], df[keep],
                           np.log(n / df[keep]).astype(np.float32), mat)
    pd.to_pickle(table, path)
    return table


def summary(table: AttributeTable) -> dict:
    out = {"films": len(table.film_ids), "attributes": len(table.names), "edges": int(table.binary.nnz)}
    for i, t in enumerate(TYPES):
        m = table.types == i
        films_with = int((table.binary[:, m].sum(axis=1) > 0).sum())
        top = np.argsort(-table.df * m)[:8]
        out[t] = {"nodes": int(m.sum()), "edges": int(table.binary[:, m].nnz), "films_with_any": films_with,
                  "top_df": [(table.names[j].split(":", 1)[1], int(table.df[j])) for j in top if m[j]]}
    return out


if __name__ == "__main__":
    import json

    import features  # pickle the table under the module name, not __main__
    print(json.dumps(features.summary(features.build_attributes(use_cache=False)), ensure_ascii=False, indent=1))
