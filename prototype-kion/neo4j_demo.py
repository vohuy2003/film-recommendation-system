"""Import, inspect and recommend from the local Neo4j Kion learning graph.

Credentials come only from environment variables. No password is stored here.
Run ``python neo4j_demo.py --help`` for commands.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ranking_core import method_for_history, rank_items


DATA = Path(__file__).resolve().parents[1] / "data" / "kion-learning"
ITEMKNN_PATH = Path(__file__).resolve().parent / "results" / "itemknn_neighbors.npz"
KION_WATCH = "(r.last_watch_dt IS NOT NULL OR r.total_dur IS NOT NULL OR r.watched_pct IS NOT NULL)"
PROFILE_INTERACTIONS = f"""
    MATCH (u)-[r:WATCHED|OPENED|FAVORITED]->(m:Movie)
    WHERE m.item_id IS NOT NULL
      AND (type(r) <> 'WATCHED' OR {KION_WATCH} OR r.demo_clicked_at IS NOT NULL)
"""
MOVIE_GENRES = """
    MATCH (m:Movie)
    WHERE m.item_id IS NOT NULL
    OPTIONAL MATCH (m)-[:IN_GENRE]->(g:Genre)
    WITH m, collect(DISTINCT g.name) AS linked_genres
    WITH m, CASE WHEN size(linked_genres) > 0 THEN linked_genres
                 ELSE [genre IN split(coalesce(m.genres, ''), ',')
                       WHERE trim(genre) <> '' | toLower(trim(genre))] END AS genres
"""
MAX_INITIAL_GENRES = 3
OPEN_WEIGHT = 0.15
FAVORITE_WEIGHT = 5.0
GENRE_ALPHA = 0.10


@dataclass(frozen=True)
class Signal:
    genre_weight: float
    knn_weight: float
    description: str


@dataclass(frozen=True)
class RecommendationView:
    rows: list[dict]
    genre_options: list[str] | None = None


@dataclass(frozen=True)
class ItemNeighbors:
    item_ids: np.ndarray
    indptr: np.ndarray
    neighbor_ids: np.ndarray
    scores: np.ndarray

    def neighbors(self, item_id: int):
        index = int(np.searchsorted(self.item_ids, item_id))
        if index == len(self.item_ids) or self.item_ids[index] != item_id:
            return ()
        start, stop = self.indptr[index:index + 2]
        return zip(self.neighbor_ids[start:stop], self.scores[start:stop])


@lru_cache(maxsize=2)
def _load_item_neighbors(path: Path, modified_ns: int, size: int) -> ItemNeighbors:
    with np.load(path, allow_pickle=False) as data:
        neighbors = ItemNeighbors(*(data[key] for key in ("item_ids", "indptr", "neighbor_ids", "scores")))
    item_ids, indptr, neighbor_ids, scores = (
        neighbors.item_ids, neighbors.indptr, neighbors.neighbor_ids, neighbors.scores,
    )
    if (
        any(array.ndim != 1 for array in (item_ids, indptr, neighbor_ids, scores))
        or any(array.dtype.kind not in "iu" for array in (item_ids, indptr, neighbor_ids))
        or scores.dtype.kind not in "iuf"
        or len(indptr) != len(item_ids) + 1
        or len(neighbor_ids) != len(scores)
        or indptr[0] != 0
        or indptr[-1] != len(scores)
        or np.any(indptr[1:] < indptr[:-1])
        or np.any(item_ids[1:] <= item_ids[:-1])
        or not np.all(np.isfinite(scores))
    ):
        raise ValueError(f"Invalid ItemKNN neighbor arrays in {path.name}")
    return neighbors


def load_item_neighbors(path: Path = ITEMKNN_PATH) -> ItemNeighbors | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _load_item_neighbors(path, stat.st_mtime_ns, stat.st_size)


def connect():
    from neo4j import GraphDatabase

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise RuntimeError("Set NEO4J_PASSWORD in this terminal before running the command.")
    driver = GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), password),
    )
    try:
        driver.verify_connectivity()
    except Exception:
        driver.close()
        raise
    return driver


def database() -> str:
    return os.environ.get("NEO4J_DATABASE", "neo4j")


def batches(rows: list[dict], size: int = 500):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def import_sample(driver) -> None:
    films = pd.read_csv(DATA / "sample_films.csv")
    events = pd.read_csv(DATA / "sample_interactions.csv")
    film_rows = []
    genre_rows = []
    for row in films.itertuples(index=False):
        item_id = int(row.item_id)
        gs = [] if pd.isna(row.genres) else [g.strip().lower() for g in row.genres.split(",") if g.strip()]
        film_rows.append({
            "item_id": item_id,
            "title": None if pd.isna(row.title) else str(row.title),
            "release_year": None if pd.isna(row.release_year) else int(row.release_year),
            "genres": None if pd.isna(row.genres) else str(row.genres),
        })
        genre_rows.extend({"item_id": item_id, "genre": g} for g in gs)
    user_rows = [{"user_id": int(u)} for u in events.user_id.unique()]
    event_rows = [{
        "user_id": int(row.user_id), "item_id": int(row.item_id),
        "last_watch_dt": str(row.last_watch_dt), "total_dur": int(row.total_dur),
        "watched_pct": None if pd.isna(row.watched_pct) else float(row.watched_pct),
    } for row in events.itertuples(index=False)]

    statements = [
        ("users", "UNWIND $rows AS row MERGE (:User {user_id: row.user_id})", user_rows),
        ("films", """UNWIND $rows AS row
            MERGE (m:Movie {item_id: row.item_id})
            SET m.title = row.title, m.release_year = row.release_year,
                m.genres = row.genres""", film_rows),
        ("watches", """UNWIND $rows AS row
            MATCH (u:User {user_id: row.user_id}), (m:Movie {item_id: row.item_id})
            MERGE (u)-[w:WATCHED]->(m)
            SET w.last_watch_dt = date(row.last_watch_dt),
                w.total_dur = row.total_dur, w.watched_pct = row.watched_pct""", event_rows),
        ("genres", """UNWIND $rows AS row
            MATCH (m:Movie {item_id: row.item_id})
            MERGE (g:Genre {name: row.genre})
            MERGE (m)-[:IN_GENRE]->(g)""", genre_rows),
    ]
    with driver.session(database=database()) as session:
        # Existing Desktop imports may already have constraints on User/Movie.
        session.run("CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE").consume()
        for label, query, rows in statements:
            for chunk in batches(rows):
                session.execute_write(lambda tx, q, data: tx.run(q, rows=data).consume(), query, chunk)
            print(f"Imported/updated {label}: {len(rows):,} source rows")
    print("Graph counts:", counts(driver))


def counts(driver) -> dict[str, int]:
    queries = {
        "User": "MATCH (n:User) RETURN count(n) AS count",
        "Movie": "MATCH (n:Movie) RETURN count(n) AS count",
        "WATCHED": f"MATCH (:User)-[r:WATCHED]->(:Movie) WHERE {KION_WATCH} RETURN count(r) AS count",
        "Genre": "MATCH (n:Genre) RETURN count(n) AS count",
        "IN_GENRE": "MATCH ()-[r:IN_GENRE]->() RETURN count(r) AS count",
    }
    with driver.session(database=database()) as session:
        return {name: int(session.run(query).single()["count"]) for name, query in queries.items()}


def _read_recommendation_data(tx, user_id: int) -> tuple[list[dict], list[dict]]:
    history = [dict(record) for record in tx.run(f"""
        MATCH (u:User {{user_id: $user_id}})
        {PROFILE_INTERACTIONS}
        RETURN m.item_id AS item_id, r.watched_pct AS watched_pct,
               CASE WHEN type(r) = 'WATCHED' AND NOT {KION_WATCH}
                    THEN 'OPENED' ELSE type(r) END AS action
    """, user_id=user_id)]
    movies = [dict(record) for record in tx.run(f"""
        {MOVIE_GENRES}
        OPTIONAL MATCH (m)<-[r:WATCHED]-(u:User)
        WHERE {KION_WATCH}
        RETURN m.item_id AS item_id, m.title AS title, m.release_year AS release_year, genres,
               count(DISTINCT u) AS popularity
    """)]
    return movies, history


def _signal(event: dict) -> Signal:
    if event["action"] == "FAVORITED":
        return Signal(FAVORITE_WEIGHT, FAVORITE_WEIGHT, "đã thêm vào Yêu thích")
    if event["action"] == "OPENED":
        return Signal(OPEN_WEIGHT, OPEN_WEIGHT, "đã mở")
    watched_pct = event["watched_pct"]
    if watched_pct is None or not math.isfinite(float(watched_pct)):
        return Signal(0.2, 1.0, "có lượt xem trong Kion")
    watched_pct = max(0.0, min(float(watched_pct), 100.0))
    return Signal(0.2 + 0.8 * watched_pct / 100.0, 1.0, f"đã xem {watched_pct:g}% trong Kion")


def _genre_affinity(
    catalog: dict[int, dict],
    item_to_row: dict[int, int],
    profile: dict[int, Signal],
) -> tuple[np.ndarray, dict[str, float]]:
    genres = sorted({genre for movie in catalog.values() for genre in movie["genres"]})
    genre_to_column = {genre: column for column, genre in enumerate(genres)}
    movie_genres = np.zeros((len(catalog), len(genres)), dtype=np.float32)
    for item_id, movie in catalog.items():
        columns = [genre_to_column[genre] for genre in movie["genres"]]
        movie_genres[item_to_row[item_id], columns] = 1.0
    movie_genres /= np.maximum(movie_genres.sum(axis=1, keepdims=True), 1)

    weights = np.zeros(len(genres), dtype=np.float32)
    for item_id, signal in sorted(profile.items()):
        weights += signal.genre_weight * movie_genres[item_to_row[item_id]]
    weights /= np.maximum(weights.sum(), 1)
    return weights @ movie_genres.T, dict(zip(genres, weights.tolist()))


def _knn_scores(
    neighbors: ItemNeighbors,
    item_to_row: dict[int, int],
    profile: dict[int, Signal],
) -> tuple[np.ndarray, dict[int, tuple[float, int]]]:
    scores = np.zeros(len(item_to_row), dtype=np.float32)
    best_neighbor: dict[int, tuple[float, int]] = {}
    for item_id, signal in sorted(profile.items()):
        for candidate, similarity in neighbors.neighbors(item_id):
            candidate = int(candidate)
            if candidate not in item_to_row or candidate in profile or similarity <= 0:
                continue
            contribution = np.float32(signal.knn_weight) * np.float32(similarity)
            scores[item_to_row[candidate]] += contribution
            if candidate not in best_neighbor or contribution > best_neighbor[candidate][0]:
                best_neighbor[candidate] = (float(contribution), item_id)
    return scores, best_neighbor


def rank_movies(
    movies: list[dict],
    history: list[dict],
    neighbors: ItemNeighbors | None = None,
    k: int = 10,
    alpha: float = GENRE_ALPHA,
    *,
    initial_genres: list[str] | None = None,
) -> list[dict]:
    if not movies or k <= 0:
        return []
    catalog = {int(movie["item_id"]): movie for movie in movies}
    profile: dict[int, Signal] = {}
    for event in history:
        item_id = int(event["item_id"])
        if item_id in catalog:
            signal = _signal(event)
            if item_id not in profile or signal.genre_weight > profile[item_id].genre_weight:
                profile[item_id] = signal

    selected_genres = set(initial_genres or []) if not profile else set()
    if selected_genres:
        catalog = {item_id: movie for item_id, movie in catalog.items()
                   if selected_genres.intersection(movie["genres"])}
        if not catalog:
            return []

    method = method_for_history(len(profile))
    if method == "itemknn" and neighbors is None:
        method = "genre_watched_pct"

    item_ids = np.fromiter(catalog, dtype=np.int64)
    item_to_row = {item_id: row for row, item_id in enumerate(catalog)}
    popularity = np.log1p(np.array([movie["popularity"] for movie in catalog.values()], dtype=np.float32))
    if (peak := popularity.max()) > 0:
        popularity /= peak

    scores = popularity
    genre_strength: dict[str, float] = {}
    best_neighbor: dict[int, tuple[float, int]] = {}
    if method == "itemknn" and neighbors is not None:
        scores, best_neighbor = _knn_scores(neighbors, item_to_row, profile)
    elif method == "genre_watched_pct":
        affinity, genre_strength = _genre_affinity(catalog, item_to_row, profile)
        scores = alpha * affinity + (1 - alpha) * popularity
    ranked = rank_items(item_ids, scores, exclude=profile, limit=k, tie_break=popularity)

    result = []
    for item_id in map(int, ranked):
        movie = catalog[item_id]
        if selected_genres:
            matched = sorted(selected_genres.intersection(movie["genres"]))
            reason = "Thể loại bạn chọn · " + ", ".join(matched)
        elif item_id in best_neighbor:
            _, source = best_neighbor[item_id]
            title = catalog[source]["title"] or f"ID {source}"
            reason = f"Tương tự «{title}», phim bạn {profile[source].description} (ItemKNN)"
        else:
            matched = sorted((genre for genre in set(movie["genres"]) if genre_strength.get(genre, 0) > 0),
                             key=lambda genre: (-genre_strength[genre], genre))
            if alpha > 0 and matched:
                reason = "Chung thể loại " + ", ".join(matched[:2]) + " với phim đã tương tác"
            elif movie["popularity"] > 0 and (alpha < 1 or method != "genre_watched_pct"):
                reason = "Phổ biến theo lượt xem trong mẫu Kion"
            else:
                reason = "Phim còn lại trong kho"
        result.append({
            "item_id": item_id, "title": movie["title"],
            "year": movie["release_year"], "popularity": movie["popularity"],
            "score": float(scores[item_to_row[item_id]]), "reason": reason,
        })
    return result


def _read_profile(tx, user_id: int) -> tuple[list[dict], list[dict], list[str] | None]:
    movies, history = _read_recommendation_data(tx, user_id)
    initial_genres = None
    if not history:
        initial_genres = tx.run("""
            OPTIONAL MATCH (u:User {user_id: $user_id})
            RETURN u.demo_initial_genres AS genres
        """, user_id=user_id).single()["genres"]
    return movies, history, initial_genres


def recommendation_view(
    driver,
    user_id: int,
    k: int = 10,
    alpha: float = GENRE_ALPHA,
    *,
    offer_genre_setup: bool = True,
) -> RecommendationView:
    with driver.session(database=database()) as session:
        movies, history, initial_genres = session.execute_read(_read_profile, user_id)
    if not movies:
        raise RuntimeError("No Movie nodes with item_id found. Import the Kion sample into the learning instance first.")
    if offer_genre_setup and not history and initial_genres is None:
        options = sorted({genre for movie in movies for genre in movie["genres"]})
        return RecommendationView([], options)
    return RecommendationView(rank_movies(movies, history, load_item_neighbors(), k, alpha,
                                          initial_genres=initial_genres))


def recommend(driver, user_id: int, k: int = 10, alpha: float = GENRE_ALPHA) -> list[dict]:
    return recommendation_view(driver, user_id, k, alpha, offer_genre_setup=False).rows


def _save_initial_genres(tx, user_id: int, genres: list[str]) -> None:
    if genres:
        available = {record["genre"] for record in tx.run(f"""
            {MOVIE_GENRES}
            UNWIND genres AS genre
            RETURN DISTINCT genre
        """)}
        if not available.issuperset(genres):
            raise ValueError("Có thể loại không còn trong kho phim.")
    tx.run(f"""
        MERGE (u:User {{user_id: $user_id}})
        WITH u
        WHERE NOT EXISTS {{ {PROFILE_INTERACTIONS} }}
        SET u.demo_initial_genres = coalesce(u.demo_initial_genres, $genres)
    """, user_id=user_id, genres=genres).consume()


def save_initial_genres(driver, user_id: int, genres: list[str]) -> None:
    choices = list(dict.fromkeys(genres))
    if len(choices) > MAX_INITIAL_GENRES:
        raise ValueError(f"Chọn tối đa {MAX_INITIAL_GENRES} thể loại.")
    with driver.session(database=database()) as session:
        session.execute_write(_save_initial_genres, user_id, choices)


def record_action(driver, user_id: int, item_id: int, action: str) -> None:
    if action == "unfavorite":
        query = """MATCH (m:Movie {item_id: $item_id})
                   OPTIONAL MATCH (:User {user_id: $user_id})-[r:FAVORITED]->(m)
                   DELETE r RETURN DISTINCT m.item_id AS item_id"""
    elif action in {"watch", "favorite"}:
        relationship = {"watch": "OPENED", "favorite": "FAVORITED"}[action]
        query = f"""MATCH (m:Movie {{item_id: $item_id}})
                    MERGE (u:User {{user_id: $user_id}})
                    MERGE (u)-[r:{relationship}]->(m) SET r.demo_updated_at = datetime()
                    RETURN m.item_id AS item_id"""
    else:
        raise ValueError(action)
    with driver.session(database=database()) as session:
        saved = session.execute_write(
            lambda tx: tx.run(query, user_id=user_id, item_id=item_id).single(),
        )
    if saved is None:
        raise ValueError(f"Movie item_id={item_id} is absent from the graph")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("import", help="Idempotently import the 500-user Kion learning sample")
    sub.add_parser("check", help="Print live Neo4j node/relationship counts")
    rec = sub.add_parser("recommend", help="Show 10 graph-backed recommendations")
    rec.add_argument("user_id", type=int)
    for name in ("watch", "favorite", "unfavorite"):
        cmd = sub.add_parser(name)
        cmd.add_argument("user_id", type=int)
        cmd.add_argument("item_id", type=int)
    args = parser.parse_args()
    with connect() as driver:
        if args.command == "import":
            import_sample(driver)
        elif args.command == "check":
            print(counts(driver))
        elif args.command == "recommend":
            for rank, row in enumerate(recommend(driver, args.user_id), 1):
                print(f"{rank:2}. {row['title']} ({row['item_id']}) | {row['reason']}")
        else:
            record_action(driver, args.user_id, args.item_id, args.command)
            print("Saved", args.command, "for user", args.user_id, "movie", args.item_id)


if __name__ == "__main__":
    main()
