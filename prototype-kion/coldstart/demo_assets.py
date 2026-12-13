"""Build the small, portable files the Neo4j demo needs (no pickles: npz / json / LightGBM text model).

Demo setting = test phase: history up to 2021-08-14, shelf = films first seen 15-22/08 (95) plus films
released 2021+ that nobody has watched yet (e.g. Black Widow, 15359).

Output: results/coldstart/demo/
  films.json        item_id, title, year, age, n_attr, pop_prior, on_shelf, attributes [[type, value]]
  attributes.json   key, type, value, idf, w (type weight * idf, the M1 edge weight)
  embeddings_bge_centered.npy, emb_mean_bge.npy   (row order = films.json)
  prior_model.txt + prior_assets.json             (popularity prior for a film added live)
  personas.json + users_watched.csv               (demo users and a sample of test-phase users)
  python_top10.json                                (reference top-10 for the parity check)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import OUT, build_phase, load_items
from embed import load_embeddings
from features import TYPES, build_attributes
from member import member_scores
from popprior import FAME_TYPES, film_static_features, fit_prior, fame_features
from ranker import M1_START
from scorers import Context

DEMO = OUT / "demo"
PERSONAS = {"A_marvel_fan": 972776, "B_romance_fan": 705}
SAMPLE_USERS = 1000


def main():
    DEMO.mkdir(parents=True, exist_ok=True)
    ph = build_phase("test", verbose=False)
    attrs = build_attributes()
    items = load_items().set_index("item_id").loc[ph.film_ids]
    year = items.release_year.to_numpy()
    shelf = ph.new | (ph.cold & (year >= 2021))
    ctx = Context(ph, attrs, shelf)

    # popularity prior: model trained before the test cutoff, saved as text for the live "add film" path
    model, names = fit_prior(attrs, ph.cutoff)
    static, s_names = film_static_features(attrs)
    fame, f_names = fame_features(attrs, ph.history, ph.cutoff)
    prior = model.predict(np.hstack([static, fame])).astype(np.float32)
    model.booster_.save_model(str(DEMO / "prior_model.txt"))
    # per-attribute fame tables so a new film's fame features can be rebuilt from its attributes
    events = ph.history
    tables = {}
    for label, frame in (("all", events), ("30d", events.loc[events.last_watch_dt >= ph.cutoff - pd.Timedelta(days=30)])):
        views = frame.item_id.value_counts().reindex(attrs.film_ids, fill_value=0).to_numpy(np.float32)
        lv, warm = np.log1p(views), (views > 0).astype(np.float32)
        attr_sum, attr_cnt = attrs.binary.T @ lv, attrs.binary.T @ warm
        tables[label] = np.where(attr_cnt > 0, attr_sum / np.maximum(attr_cnt, 1), 0).astype(float).round(5).tolist()
    (DEMO / "prior_assets.json").write_text(json.dumps({
        "feature_names": names, "static_names": s_names, "fame_names": f_names, "fame_types": list(FAME_TYPES),
        "fame_tables": tables}), encoding="utf-8")

    w = np.array([M1_START.get(t, 0.0) for t in TYPES], np.float32)[attrs.types] * attrs.idf
    attributes = [{"key": str(k), "type": TYPES[t], "value": str(k).split(":", 1)[1], "idf": float(i), "w": float(x)}
                  for k, t, i, x in zip(attrs.names, attrs.types, attrs.idf, w)]
    (DEMO / "attributes.json").write_text(json.dumps(attributes, ensure_ascii=False), encoding="utf-8")
    b = attrs.binary.tocsr()
    films = []
    for r, fid in enumerate(ph.film_ids):
        cols = b.indices[b.indptr[r]:b.indptr[r + 1]]
        films.append({"item_id": int(fid), "title": str(items.title.iloc[r]),
                      "year": None if pd.isna(year[r]) else int(year[r]),
                      "n_attr": int(len(cols)), "pop_prior": float(prior[r]), "on_shelf": bool(shelf[r]),
                      "attributes": [str(attrs.names[c]) for c in cols]})
    (DEMO / "films.json").write_text(json.dumps(films, ensure_ascii=False), encoding="utf-8")
    raw = np.load(OUT / "cache" / "emb_bge.npy")
    np.save(DEMO / "emb_mean_bge.npy", raw.mean(axis=0))
    np.save(DEMO / "embeddings_bge_centered.npy", load_embeddings("bge"))

    # users: personas + a fixed sample of the test cold cohort
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(ph.cold_cohort, SAMPLE_USERS, replace=False))
    persona_rows = np.searchsorted(ph.user_ids, list(PERSONAS.values()))
    rows = np.unique(np.concatenate([rows, persona_rows]))
    uids = ph.user_ids[rows]
    watched = ph.history.loc[ph.history.user_id.isin(uids), ["user_id", "item_id", "last_watch_dt", "watched_pct"]]
    watched.assign(last_watch_dt=watched.last_watch_dt.dt.strftime("%Y-%m-%d")).to_csv(DEMO / "users_watched.csv", index=False)
    rs, _ = member_scores(ctx, rows)
    top = ctx.cand_ids[np.argsort(-rs, axis=1, kind="stable")[:, :10]]
    (DEMO / "python_top10.json").write_text(json.dumps({str(u): t.tolist() for u, t in zip(uids, top)}), encoding="utf-8")
    (DEMO / "personas.json").write_text(json.dumps(PERSONAS), encoding="utf-8")
    print(json.dumps({"films": len(films), "attributes": len(attributes), "shelf": int(shelf.sum()),
                      "users": len(uids), "watched_rows": len(watched),
                      "persona_top3": {k: [films[int(np.searchsorted(ph.film_ids, i))]["title"] for i in top[np.searchsorted(uids, v)][:3]]
                                       for k, v in PERSONAS.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
