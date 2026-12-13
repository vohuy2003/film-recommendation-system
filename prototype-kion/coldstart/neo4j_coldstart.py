"""Cold-film member inside Neo4j: import, real-time recommendation, parity, latency, live "add film".

Runs against a SEPARATE, EMPTY database (default bolt://127.0.0.1:7688, DBMS "kion-coldstart").  It
refuses to import into a database that already holds the old demo graph (:Movie nodes).

Graph
  (:Film {item_id, title, year, n_attr, pop_prior, on_shelf, embedding[384]})
  (:Attribute:Genre|Country|Director|Actor|Keyword|Decade|AgeRating {key, value, idf, w})
  (Film)-[:IN_GENRE|FROM_COUNTRY|DIRECTED_BY|STARS|HAS_KEYWORD|IN_DECADE|RATED]->(Attribute)
  (:User {user_id})-[:WATCHED {last_watch_dt, watched_pct}]->(Film)
  VECTOR INDEX film_embedding ON Film.embedding (384, cosine)

Score for a user (identical to member.py, checked by `parity`):
  m1  = Σ over paths (u)-[w:WATCHED]->(j)-->(a:Attribute)<--(i:Film {on_shelf}) of (0.3+0.7·pct/100)·a.w,
        divided by sqrt(i.n_attr)                               <- one Cypher query (meta-path kNN)
  emb = cos(normalised Σ_j weight_j · emb_j, emb_i)            <- embeddings read from the graph
  pop = i.pop_prior
  score = z(m1) + z(emb) + z(pop), z over the shelf films for this user.

Usage (PowerShell, password asked if NEO4J_PASSWORD is not set):
  python prototype-kion/coldstart/neo4j_coldstart.py import
  python prototype-kion/coldstart/neo4j_coldstart.py recommend 972776
  python prototype-kion/coldstart/neo4j_coldstart.py parity
  python prototype-kion/coldstart/neo4j_coldstart.py latency
  python prototype-kion/coldstart/neo4j_coldstart.py add-film prototype-kion/coldstart/sample_new_film.json
  python prototype-kion/coldstart/neo4j_coldstart.py ppr-check        (needs the GDS plugin)
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import statistics
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / "results" / "coldstart" / "demo"
REL = {"genre": ("Genre", "IN_GENRE"), "country": ("Country", "FROM_COUNTRY"), "director": ("Director", "DIRECTED_BY"),
       "actor": ("Actor", "STARS"), "keyword": ("Keyword", "HAS_KEYWORD"), "decade": ("Decade", "IN_DECADE"),
       "age": ("AgeRating", "RATED"), "collection": ("Collection", "PART_OF")}
M1_QUERY = """
MATCH (u:User {user_id: $uid})-[w:WATCHED]->(j:Film)-->(a:Attribute)<--(i:Film {on_shelf: true})
WHERE NOT EXISTS { (u)-[:WATCHED]->(i) }
WITH i, sum((0.3 + 0.7 * CASE WHEN w.watched_pct > 100 THEN 1.0 WHEN w.watched_pct < 0 THEN 0.0
                              ELSE w.watched_pct / 100.0 END) * a.w) AS raw
RETURN i.item_id AS item_id, raw / sqrt(toFloat(i.n_attr)) AS m1
"""
SHELF_QUERY = """
MATCH (i:Film {on_shelf: true})
WHERE NOT EXISTS { (:User {user_id: $uid})-[:WATCHED]->(i) }
RETURN i.item_id AS item_id, i.pop_prior AS pop, i.embedding AS emb, i.title AS title
ORDER BY item_id
"""
HISTORY_QUERY = """
MATCH (:User {user_id: $uid})-[w:WATCHED]->(j:Film)
RETURN j.embedding AS emb, w.watched_pct AS pct
"""
WHY_QUERY = """
MATCH (u:User {user_id: $uid})-[:WATCHED]->(j:Film)-->(a:Attribute)<--(i:Film {item_id: $item})
RETURN a.value AS shared, labels(a) AS kind, a.w AS weight, collect(DISTINCT j.title)[0..2] AS because
ORDER BY weight DESC LIMIT 3
"""


def connect():
    from neo4j import GraphDatabase
    # password: env NEO4J_PASSWORD, else the local file <project>/.neo4j-coldstart-password (never commit or
    # paste it anywhere), else ask in the terminal
    secret_file = HERE.parent.parent / ".neo4j-coldstart-password"
    password = os.environ.get("NEO4J_PASSWORD") or (secret_file.read_text(encoding="utf-8").strip()
                                                    if secret_file.exists() else None)
    password = password or getpass.getpass("Neo4j password (kion-coldstart): ")
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7688"),
                                  auth=(os.environ.get("NEO4J_USER", "neo4j"), password))
    driver.verify_connectivity()
    return driver


def database() -> str:
    return os.environ.get("NEO4J_DATABASE", "neo4j")


def run(driver, query, **params):
    records, _, _ = driver.execute_query(query, params, database_=database())
    return records


def batches(rows, size=1000):
    for s in range(0, len(rows), size):
        yield rows[s:s + size]


# ----------------------------------------------------------------------------------------------
def cmd_import(driver, users: bool = True):
    if run(driver, "MATCH (m:Movie) RETURN count(m) AS n")[0]["n"]:
        raise SystemExit("This database has :Movie nodes (old demo graph). Use the separate kion-coldstart DBMS.")
    t0 = time.perf_counter()
    films = json.loads((DEMO / "films.json").read_text(encoding="utf-8"))
    attrs = json.loads((DEMO / "attributes.json").read_text(encoding="utf-8"))
    emb = np.load(DEMO / "embeddings_bge_centered.npy")
    for q in ["CREATE CONSTRAINT film_id IF NOT EXISTS FOR (f:Film) REQUIRE f.item_id IS UNIQUE",
              "CREATE CONSTRAINT attr_key IF NOT EXISTS FOR (a:Attribute) REQUIRE a.key IS UNIQUE",
              "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
              "CREATE INDEX film_shelf IF NOT EXISTS FOR (f:Film) ON (f.on_shelf)"]:
        run(driver, q)
    for t, (label, _) in REL.items():
        rows = [a for a in attrs if a["type"] == t]
        for b in batches(rows):
            run(driver, f"UNWIND $rows AS r MERGE (a:Attribute {{key: r.key}}) SET a:{label}, a.value = r.value, "
                        f"a.idf = r.idf, a.w = r.w", rows=b)
    rows = [{"item_id": f["item_id"], "title": f["title"], "year": f["year"], "n_attr": f["n_attr"],
             "pop_prior": f["pop_prior"], "on_shelf": f["on_shelf"], "embedding": emb[k].tolist()}
            for k, f in enumerate(films)]
    for b in batches(rows, 500):
        run(driver, "UNWIND $rows AS r MERGE (f:Film {item_id: r.item_id}) SET f += r", rows=b)
    for t, (label, rel) in REL.items():
        edges = [{"item_id": f["item_id"], "key": k} for f in films for k in f["attributes"] if k.startswith(t + ":")]
        for b in batches(edges, 5000):
            run(driver, f"UNWIND $rows AS r MATCH (f:Film {{item_id: r.item_id}}) MATCH (a:Attribute {{key: r.key}}) "
                        f"MERGE (f)-[:{rel}]->(a)", rows=b)
    run(driver, "CREATE VECTOR INDEX film_embedding IF NOT EXISTS FOR (f:Film) ON (f.embedding) "
                "OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}")
    if users:
        import csv
        with open(DEMO / "users_watched.csv", encoding="utf-8") as fh:
            rows = [{"user_id": int(r["user_id"]), "item_id": int(r["item_id"]), "date": r["last_watch_dt"],
                     "pct": float(r["watched_pct"])} for r in csv.DictReader(fh)]
        for b in batches(rows, 5000):
            run(driver, "UNWIND $rows AS r MERGE (u:User {user_id: r.user_id}) WITH u, r "
                        "MATCH (f:Film {item_id: r.item_id}) MERGE (u)-[w:WATCHED]->(f) "
                        "SET w.last_watch_dt = date(r.date), w.watched_pct = r.pct", rows=b)
    counts = {k: run(driver, q)[0]["n"] for k, q in {
        "Film": "MATCH (f:Film) RETURN count(f) AS n", "Attribute": "MATCH (a:Attribute) RETURN count(a) AS n",
        "film_attribute_edges": "MATCH (:Film)-[r]->(:Attribute) RETURN count(r) AS n",
        "User": "MATCH (u:User) RETURN count(u) AS n", "WATCHED": "MATCH ()-[r:WATCHED]->() RETURN count(r) AS n",
        "on_shelf": "MATCH (f:Film {on_shelf: true}) RETURN count(f) AS n"}.items()}
    counts["seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(counts))
    return counts


# ----------------------------------------------------------------------------------------------
def z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 1e-9 else 1.0)


def recommend(driver, uid: int, k: int = 10, explain: bool = False) -> list[dict]:
    shelf = run(driver, SHELF_QUERY, uid=uid)
    ids = np.array([r["item_id"] for r in shelf])
    pop = np.array([r["pop"] for r in shelf], np.float32)
    E = np.array([r["emb"] for r in shelf], np.float32)
    m1 = np.zeros(len(ids), np.float32)
    pos = {i: n for n, i in enumerate(ids.tolist())}
    for r in run(driver, M1_QUERY, uid=uid):
        if r["item_id"] in pos:
            m1[pos[r["item_id"]]] = r["m1"]
    hist = run(driver, HISTORY_QUERY, uid=uid)
    if hist:
        H = np.array([r["emb"] for r in hist], np.float32)
        w = np.array([0.3 + 0.7 * min(max(r["pct"] or 0.0, 0.0), 100.0) / 100 for r in hist], np.float32)
        prof = w @ H
        prof /= max(np.linalg.norm(prof), 1e-9)
        cos = E @ prof
    else:
        cos = np.zeros(len(ids), np.float32)
    score = z(m1) + z(cos) + z(pop)
    order = np.lexsort((ids, -score))[:k]
    out = [{"item_id": int(ids[o]), "title": shelf[o]["title"], "score": float(score[o]),
            "m1": float(m1[o]), "emb": float(cos[o]), "pop_prior": float(pop[o])} for o in order]
    if explain:
        for rec in out:
            rec["why"] = [dict(r) for r in run(driver, WHY_QUERY, uid=uid, item=rec["item_id"])]
    return out


def cmd_parity(driver, limit: int = 200):
    ref = json.loads((DEMO / "python_top10.json").read_text())
    users = sorted(ref)[:limit]
    exact = same_set = 0
    for u in users:
        got = [r["item_id"] for r in recommend(driver, int(u))]
        exact += got == ref[u]
        same_set += set(got) == set(ref[u])
    res = {"users": len(users), "identical_top10_order": exact / len(users), "identical_top10_set": same_set / len(users)}
    print(json.dumps(res))
    return res


def cmd_latency(driver, n: int = 100):
    users = sorted(json.loads((DEMO / "python_top10.json").read_text()))[:n]
    times = []
    for u in users:
        t = time.perf_counter()
        recommend(driver, int(u))
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    res = {"calls": n, "median_ms": round(statistics.median(times), 1), "p95_ms": round(times[int(0.95 * n) - 1], 1),
           "max_ms": round(times[-1], 1)}
    print(json.dumps(res))
    return res


# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def prior_for_new_film(attr_keys: list[str], year: int, age: float, desc_words: int, has_actors: bool) -> float:
    """Rebuild the popularity-prior features of popprior.py for one film and run the saved model."""
    import lightgbm as lgb
    assets = json.loads((DEMO / "prior_assets.json").read_text(encoding="utf-8"))
    attrs = json.loads((DEMO / "attributes.json").read_text(encoding="utf-8"))
    index = {a["key"]: n for n, a in enumerate(attrs)}
    feats = {"release_year": year, "is_2020plus": float(year >= 2020), "age_rating": age, "desc_words": desc_words,
             "no_actors": float(not has_actors)}
    for name in assets["static_names"][5:]:
        feats[name] = float(name in attr_keys)
    for label in ("all", "30d"):
        table = assets["fame_tables"][label]
        for t in assets["fame_types"]:
            vals = [table[index[k]] for k in attr_keys if k in index and attrs[index[k]]["type"] == t]
            if f"fame_{label}_{t}_mean" in assets["fame_names"]:
                feats[f"fame_{label}_{t}_mean"] = float(np.mean(vals)) if vals else 0.0
                feats[f"fame_{label}_{t}_max"] = float(np.max(vals)) if vals else 0.0
    x = np.array([[feats[n] for n in assets["feature_names"]]], np.float32)
    return float(lgb.Booster(model_file=str(DEMO / "prior_model.txt")).predict(x)[0])


def cmd_add_film(driver, path: str):
    """Add a film that is not in Kion: embed its text, link it to EXISTING attribute nodes, put it on the shelf."""
    sys_path = str(HERE)
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from features import genre_tokens, decade_token
    film = json.loads(Path(path).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    keys = [f"genre:{g}" for g in genre_tokens(", ".join(film.get("genres", [])))]
    keys += [f"country:{c.lower()}" for c in film.get("countries", [])]
    keys += [f"director:{d.lower()}" for d in film.get("directors", [])]
    keys += [f"actor:{a.lower()}" for a in film.get("actors", [])[:5]]
    keys += [f"keyword:{k.lower()}" for k in film.get("keywords", [])]
    keys += [f"decade:{d}" for d in decade_token(film.get("year"))]
    if film.get("age_rating") is not None:
        keys.append(f"age:{int(film['age_rating'])}+")
    existing = [r["key"] for r in run(driver, "UNWIND $keys AS k MATCH (a:Attribute {key: k}) RETURN a.key AS key", keys=keys)]
    text = f"{film['title']}. {film['description']} Keywords: {', '.join(film.get('keywords', [])[:25])}"
    vec = _embedder().encode([text], normalize_embeddings=True)[0]
    vec = vec - np.load(DEMO / "emb_mean_bge.npy")
    vec = (vec / np.linalg.norm(vec)).astype(np.float32)
    prior = prior_for_new_film(existing, int(film.get("year", 2021)), float(film.get("age_rating", 16)),
                               len(film["description"].split()), bool(film.get("actors")))
    run(driver, "MERGE (f:Film {item_id: $id}) SET f.title = $title, f.year = $year, f.n_attr = $n, "
                "f.pop_prior = $prior, f.on_shelf = true, f.embedding = $emb, f.added_live = datetime()",
        id=int(film["item_id"]), title=film["title"], year=int(film.get("year", 2021)), n=max(len(existing), 1),
        prior=prior, emb=vec.tolist())
    for key in existing:
        t = key.split(":", 1)[0]
        run(driver, f"MATCH (f:Film {{item_id: $id}}), (a:Attribute {{key: $key}}) MERGE (f)-[:{REL[t][1]}]->(a)",
            id=int(film["item_id"]), key=key)
    similar = run(driver, "CALL db.index.vector.queryNodes('film_embedding', 6, $emb) YIELD node, score "
                          "WHERE node.item_id <> $id RETURN node.title AS title, round(score, 3) AS cos",
                  emb=vec.tolist(), id=int(film["item_id"]))
    res = {"added": film["title"], "linked_attributes": len(existing), "of_listed": len(keys), "pop_prior": round(prior, 3),
           "nearest_by_vector_index": [dict(r) for r in similar], "ms": round((time.perf_counter() - t0) * 1000, 1)}
    print(json.dumps(res, ensure_ascii=False))
    return res


def cmd_remove_film(driver, item_id: int):
    run(driver, "MATCH (f:Film {item_id: $id}) WHERE f.added_live IS NOT NULL DETACH DELETE f", id=item_id)


def cmd_ppr_check(driver, users: int = 20):
    """Compare the Python PPR (ppr.py) with gds.pageRank(sourceNodes) on a few users: top-10 overlap."""
    import sys
    sys.path.insert(0, str(HERE))
    run(driver, "CALL gds.graph.drop('coldstart_content', false) YIELD graphName RETURN graphName")
    run(driver, "MATCH (f:Film)-[r]->(a:Attribute) WITH gds.graph.project('coldstart_content', f, a, "
                "{relationshipProperties: {w: a.w}}, {undirectedRelationshipTypes: ['*']}) AS g RETURN g.graphName")
    ref = sorted(json.loads((DEMO / "python_top10.json").read_text()))[:users]
    overlaps = []
    for u in ref:
        rows = run(driver, """
            MATCH (:User {user_id: $uid})-[:WATCHED]->(j:Film) WITH collect(j) AS src
            CALL gds.pageRank.stream('coldstart_content', {sourceNodes: src, dampingFactor: 0.85,
                 relationshipWeightProperty: 'w', maxIterations: 30})
            YIELD nodeId, score WITH gds.util.asNode(nodeId) AS n, score
            WHERE n:Film AND n.on_shelf RETURN n.item_id AS item_id, score ORDER BY score DESC LIMIT 10""", uid=int(u))
        overlaps.append([r["item_id"] for r in rows])
    run(driver, "CALL gds.graph.drop('coldstart_content', false) YIELD graphName RETURN graphName")
    print(json.dumps({"users": len(ref), "gds_top10_example": overlaps[0]}))
    return overlaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["import", "recommend", "parity", "latency", "add-film", "remove-film", "ppr-check"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args()
    driver = connect()
    try:
        if a.command == "import":
            cmd_import(driver)
        elif a.command == "recommend":
            for r in recommend(driver, int(a.arg or 972776), explain=True):
                print(json.dumps(r, ensure_ascii=False, default=str))
        elif a.command == "parity":
            cmd_parity(driver)
        elif a.command == "latency":
            cmd_latency(driver)
        elif a.command == "add-film":
            cmd_add_film(driver, a.arg or str(HERE / "sample_new_film.json"))
        elif a.command == "remove-film":
            cmd_remove_film(driver, int(a.arg))
        elif a.command == "ppr-check":
            cmd_ppr_check(driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
