"""Live Neo4j demo: python -m streamlit run prototype-kion/app_neo4j.py"""

from __future__ import annotations

import streamlit as st

from neo4j_demo import MAX_INITIAL_GENRES, connect, counts, recommendation_view, record_action, save_initial_genres


def save_action(user_id: int, item_id: int, action: str, error_message: str) -> None:
    try:
        with connect() as driver:
            record_action(driver, user_id, item_id, action)
    except Exception as exc:
        st.session_state["action_error"] = f"{error_message} ({exc})"


def save_genre_setup(user_id: int, genres: list[str]) -> None:
    try:
        with connect() as driver:
            save_initial_genres(driver, user_id, genres)
    except Exception as exc:
        st.session_state["action_error"] = f"Không lưu được lựa chọn thể loại. ({exc})"


def main():
    st.set_page_config(page_title="Kion + Neo4j", layout="wide")
    st.title("Gợi ý phim qua Neo4j")
    st.caption("Bản demo trên mẫu Kion 500 người dùng. Neo4j lưu thao tác mở phim và Yêu thích. Danh sách được tính lại sau mỗi thao tác.")
    if action_error := st.session_state.pop("action_error", None):
        st.error(action_error)

    try:
        with connect() as driver:
            stats = counts(driver)
    except Exception as exc:
        st.error(f"Chưa kết nối được Neo4j: {exc}")
        st.info("Bật instance kion-learning, đặt biến môi trường NEO4J_PASSWORD rồi chạy lại ứng dụng.")
        st.stop()

    st.write(f"Graph hiện có: {stats['User']:,} người dùng · {stats['Movie']:,} phim · "
             f"{stats['WATCHED']:,} lượt xem Kion · {stats['Genre']:,} thể loại")
    user_id = int(st.number_input("Mã người dùng", min_value=1, value=705, step=1))
    st.caption("Thử 705 (đã có lịch sử) hoặc 10000000 (hồ sơ mới).")

    try:
        with connect() as driver:
            view = recommendation_view(driver, user_id)
    except Exception as exc:
        st.error(f"Không tính được gợi ý: {exc}")
        st.stop()

    if view.genre_options is not None:
        selected = st.multiselect(f"Chọn tối đa {MAX_INITIAL_GENRES} thể loại bạn muốn xem",
                                  view.genre_options, max_selections=MAX_INITIAL_GENRES,
                                  key=f"initial_genres_{user_id}")
        confirm, skip = st.columns(2)
        confirm.button("Xem gợi ý", disabled=not selected, on_click=save_genre_setup, args=(user_id, selected))
        skip.button("Bỏ qua", on_click=save_genre_setup, args=(user_id, []))
        return

    rows = view.rows
    st.subheader("Phim gợi ý")
    if not rows:
        st.info("Hiện chưa có phim phù hợp.")
        return
    st.dataframe(
        [{"Hạng": rank, "Phim": row["title"], "ID": row["item_id"],
          "Năm": row["year"], "Lý do": row["reason"]}
         for rank, row in enumerate(rows, 1)],
        hide_index=True, use_container_width=True,
    )
    if rows:
        by_id = {r["item_id"]: r for r in rows}
        chosen = st.selectbox("Chọn một phim trong danh sách để thử", list(by_id),
                              format_func=lambda movie_id: f"{by_id[movie_id]['title']} (ID {movie_id})")
        left, right = st.columns(2)
        left.button("Bấm Xem phim", use_container_width=True, on_click=save_action,
                    args=(user_id, chosen, "watch", "Không lưu được thao tác mở phim."))
        right.button("Thêm vào Yêu thích", use_container_width=True, on_click=save_action,
                     args=(user_id, chosen, "favorite", "Không lưu được Yêu thích."))
    st.caption("Bấm Xem phim ghi nhận thao tác mở phim. Tỷ lệ xem đến từ dữ liệu Kion. Nút Yêu thích ghi nhận lựa chọn của bạn.")


if __name__ == "__main__":
    main()
