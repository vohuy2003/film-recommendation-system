"""Small offline UI for demonstrating recommendations on the Kion learning sample.

Run: python -m streamlit run prototype-kion/app.py
The UI reads CSV files. The separate neo4j.cypher file runs on Neo4j Desktop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


DATA = Path(__file__).resolve().parents[1] / "data" / "kion-learning"


@st.cache_data
def load():
    interactions = pd.read_csv(DATA / "sample_interactions.csv")
    films = pd.read_csv(DATA / "sample_films.csv").drop_duplicates("item_id")
    films["genres_list"] = films.genres.fillna("").map(
        lambda x: [g.strip().lower() for g in x.split(",") if g.strip()]
    )
    popularity = interactions.groupby("item_id").size()
    films["popularity"] = films.item_id.map(popularity).fillna(0).astype(int)
    films["pop_score"] = np.log1p(films.popularity) / np.log1p(films.popularity.max())
    return interactions, films


def recommend(interactions: pd.DataFrame, films: pd.DataFrame, user_id, watched, favorites):
    historical = interactions.loc[interactions.user_id.eq(user_id)] if user_id is not None else interactions.iloc[:0]
    strength = {}
    for row in historical.itertuples(index=False):
        pct = 0 if pd.isna(row.watched_pct) else float(row.watched_pct)
        strength[int(row.item_id)] = 0.2 + 0.8 * max(0, min(pct, 100)) / 100
    for movie_id in watched:
        strength[movie_id] = max(strength.get(movie_id, 0), 0.8)
    for movie_id in favorites:
        strength[movie_id] = strength.get(movie_id, 0) + 5.0
    genre_strength = {}
    genre_by_item = dict(zip(films.item_id, films.genres_list))
    for movie_id, weight in strength.items():
        gs = genre_by_item.get(movie_id, [])
        for g in gs:
            genre_strength[g] = genre_strength.get(g, 0) + weight / len(gs)
    denom = sum(genre_strength.values())
    exclude = set(historical.item_id.astype(int)) | set(watched)
    candidate = films.loc[~films.item_id.isin(exclude)].copy()
    candidate["genre_score"] = candidate.genres_list.map(
        lambda gs: sum(genre_strength.get(g, 0) for g in gs) / max(len(gs), 1) / max(denom, 1)
    )
    candidate["score"] = 0.75 * candidate.pop_score + 0.25 * candidate.genre_score
    candidate["reason"] = candidate.genres_list.map(
        lambda gs: (
            "Chung thể loại: " + ", ".join(sorted(gs, key=lambda g: genre_strength.get(g, 0), reverse=True)[:2])
            if genre_strength and any(genre_strength.get(g, 0) > 0 for g in gs)
            else "Phổ biến trong dữ liệu mẫu"
        )
    )
    return candidate.sort_values(["score", "item_id"], ascending=[False, True]).head(10)


def main():
    st.set_page_config(page_title="Kion: gợi ý phim", layout="wide")
    interactions, films = load()
    st.title("Thử nghiệm gợi ý phim từ đồ thị")
    st.caption("Mẫu Kion: 500 người dùng, 2.118 phim, 6.608 lượt xem. Giao diện này đọc CSV; truy vấn Neo4j nằm trong neo4j.cypher.")

    users = sorted(interactions.user_id.unique().tolist())
    choice = st.selectbox("Chọn hồ sơ", ["Người dùng mới"] + users, index=0)
    user_id = None if choice == "Người dùng mới" else int(choice)
    key = str(choice)
    if "profiles" not in st.session_state:
        st.session_state.profiles = {}
    state = st.session_state.profiles.setdefault(key, {"watched": set(), "favorites": set()})

    options = dict(zip(films.item_id.astype(int), films.title.fillna("(không tên)")))
    selected = st.selectbox("Chọn một phim để thử thao tác", sorted(options), format_func=lambda x: f"{options[x]} (ID {x})")
    col1, col2 = st.columns(2)
    if col1.button("Bấm Xem phim", use_container_width=True):
        state["watched"].add(selected)
        st.rerun()
    if col2.button("Bật / tắt Yêu thích", use_container_width=True):
        if selected in state["favorites"]:
            state["favorites"].remove(selected)
        else:
            state["favorites"].add(selected)
        st.rerun()

    st.write(f"Đã bấm xem trong phiên: {len(state['watched'])} phim · Yêu thích trong phiên: {len(state['favorites'])} phim")
    recs = recommend(interactions, films, user_id, state["watched"], state["favorites"])
    st.subheader("10 phim gợi ý")
    if user_id is None and not state["watched"] and not state["favorites"]:
        st.info("Hồ sơ mới: danh sách khởi đầu dựa trên độ phổ biến, chưa cá nhân hóa.")
    st.dataframe(
        recs[["item_id", "title", "release_year", "genres", "popularity", "reason"]].rename(
            columns={"item_id": "Mã phim", "title": "Tên phim", "release_year": "Năm",
                     "genres": "Thể loại", "popularity": "Lượt xem trong mẫu", "reason": "Lý do"}
        ), hide_index=True, use_container_width=True,
    )
    st.caption("Thao tác trong màn demo chỉ được lưu trong phiên trình duyệt. Chúng không phải lượt xem có sẵn trong dữ liệu Kion.")


if __name__ == "__main__":
    main()
