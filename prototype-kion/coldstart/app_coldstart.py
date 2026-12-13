"""Streamlit page: personalised "New on the shelf" row from Neo4j (cold-film member).

Run (PowerShell, from the project folder, with the kion-coldstart DBMS started):
  $env:NEO4J_URI = 'bolt://127.0.0.1:7688'
  .venv-coldstart\\Scripts\\python -m streamlit run prototype-kion\\coldstart\\app_coldstart.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neo4j_coldstart as nc  # noqa: E402

st.set_page_config(page_title="Phim mới cho bạn", layout="wide")
st.title("Phim mới lên kệ, xếp theo sở thích của bạn")
st.caption("Thành viên thứ 5 của ensemble: graph metadata (Neo4j) + embedding mô tả (vector index) + độ hot ước lượng. "
           "Phim mới chưa có lượt xem nào, nên Mult‑VAE / EASE / eSASRec không chấm được.")


@st.cache_resource
def driver():
    return nc.connect()


personas = json.loads((nc.DEMO / "personas.json").read_text())
labels = {"A: hay xem Marvel/Avengers": personas["A_marvel_fan"], "B: hay xem phim tình cảm": personas["B_romance_fan"]}
choice = st.sidebar.radio("Hồ sơ", list(labels) + ["Nhập user_id"])
uid = labels.get(choice) or st.sidebar.number_input("user_id", value=972776, step=1)

d = driver()
hist = nc.run(d, "MATCH (:User {user_id: $uid})-[w:WATCHED]->(f:Film) RETURN f.title AS title, w.last_watch_dt AS date "
                 "ORDER BY date DESC LIMIT 12", uid=int(uid))
with st.sidebar.expander("Lịch sử xem gần đây", expanded=True):
    for r in hist:
        st.write(f"• {r['title']}")

col1, col2 = st.sidebar.columns(2)
if col1.button("Thêm phim Marvel mới (demo)"):
    res = nc.cmd_add_film(d, str(HERE / "sample_new_film.json"))
    st.sidebar.success(f"Đã thêm '{res['added']}' trong {res['ms']} ms, nối {res['linked_attributes']} thuộc tính")
if col2.button("Gỡ phim demo"):
    nc.cmd_remove_film(d, 900001)
    st.sidebar.info("Đã gỡ phim demo")

t = time.perf_counter()
recs = nc.recommend(d, int(uid), k=10, explain=True)
ms = (time.perf_counter() - t) * 1000
st.subheader(f"Hàng “Phim mới” cho user {uid}  ·  {ms:.0f} ms")
for n, r in enumerate(recs, 1):
    why = "; ".join(f"{w['shared']} (vì đã xem {', '.join(w['because'])})" for w in r.get("why", [])) or "độ hot ước lượng / mô tả gần sở thích"
    st.markdown(f"**{n}. {r['title']}**  \n<small>graph {r['m1']:.2f} · mô tả {r['emb']:.2f} · hot {r['pop_prior']:.2f} — {why}</small>",
                unsafe_allow_html=True)
