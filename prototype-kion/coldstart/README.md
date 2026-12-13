# Thành viên thứ 5: gợi ý phim mới lên kệ (item cold start) bằng graph

Ngày chạy: 12/12/2026 · CPU (không dùng GPU) · Giao thức: `GIAO_THUC_CHAM_DIEM.md` (chọn trên val, test chạy **một lần**) · Kế hoạch gốc: `coldstart-plan/KE_HOACH_PHIM_MOI_GRAPH.md`.

## 1. Kết quả chính

**Bảng cold-only** (user thuộc `val_full`/`test_full` có xem ít nhất 1 phim mới; xếp hạng trong các phim lên kệ của tuần; đáp án = phim mới user đã xem).

| Phương pháp | val NDCG@10 | val HitRate@10 | **test NDCG@10** | test Recall@10 | test HitRate@10 |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 0,0234 | 6,2% | 0,0512 | 10,7% | 13,8% |
| Mới nhất theo năm phát hành | 0,0253 | 4,3% | 0,1171 | 23,4% | 25,4% |
| Chỉ thể loại (demo Neo4j cũ) | 0,0576 | 16,4% | 0,0726 | 14,7% | 19,2% |
| Độ hot ước lượng từ metadata (M0) | 0,0747 | 24,1% | 0,1259 | 33,8% | 41,0% |
| M1: kNN metadata qua meta-path | 0,1088 | 27,6% | 0,1190 | 23,7% | 27,7% |
| M2: embedding mô tả (bge‑small) | 0,0775 | 18,6% | 0,0867 | 16,1% | 20,0% |
| M3: Personalized PageRank | 0,0697 | 18,2% | 0,1057 | 20,3% | 24,8% |
| M1 + M2 | 0,1226 | 29,1% | 0,1339 | 25,4% | 29,6% |
| M1 + độ hot | 0,1151 | 28,8% | 0,1356 | 28,8% | 33,3% |
| **Chốt: M1 + M2 + độ hot** | **0,1377** | **33,4%** | **0,1659** | **32,4%** | **37,5%** |

- Cohort: val 4.928 user / 187 phim mới; test 2.646 user / 95 phim mới.
- So sánh ghép cặp trên **test** (bootstrap 95%, theo user): bản chốt hơn M1 **+0,047** [0,040; 0,054], hơn độ hot **+0,040** [0,028; 0,051], hơn chỉ thể loại **+0,093** [0,085; 0,102] (Wilcoxon p ≈ 2·10⁻⁸⁵). Cả ba khoảng tin cậy không chứa 0.
- Trên val, các khoảng tương ứng cũng dương: so với M1 +0,029 [0,024; 0,034].

**Trộn vào top 10 chính** (kho mở rộng = kho giao thức + phim mới; ensemble tạm EASE + 0,3·hot, xem mục 4):

| | NDCG@10 tổng | chỉ phim cũ | chỉ phim mới | Coverage@10 |
|---|---:|---:|---:|---:|
| val, k = 0 (không chèn) | 0,09944 | 0,10029 | 0 | 0,135 |
| val, k = 1 ở vị trí 5 cho 1% user hay xem phim mới sớm | 0,09943 | 0,10025 | 0,0013 | 0,138 |
| test, k = 0 | 0,09750 | 0,09799 | 0 | 0,137 |
| test, k = 1 có cổng (như trên) | 0,09748 | 0,09795 | 0,0014 | 0,140 |

Chèn phim mới vào danh sách chính **không làm tăng** NDCG tổng. Đã thử 2 × 3 vị trí × 7 ngưỡng × 3 loại cổng trên val, cấu hình tốt nhất chỉ hòa (−0,00001, khoảng tin cậy chứa 0). Vì vậy **danh sách chính giữ k = 0**. Phim mới hiển thị ở **hàng riêng "Phim mới" trên Home**, là nơi bảng cold-only ở trên đo đúng việc cần đo. Lý do (đo trên val): chỉ 7,4% user `val_full` xem phim mới trong tuần, trong khi vị trí 5–10 của ensemble trúng phim cũ thường xuyên hơn. Một cổng "người hay xem phim mới sớm" nâng tỉ lệ này lên 29% ở nhóm 2% đầu, nhưng vẫn chưa đủ.

## 2. Định nghĩa và giao thức

- **Phim mới** = phim lẻ có lượt xem đầu tiên trong cửa sổ đánh giá (Kion không có ngày lên kệ). **Tập ứng viên = các phim lên kệ trong tuần.** Nền tảng thật biết ngày lên kệ của phim mình, còn Kion thì không, nên ngày xem đầu tiên dùng thay ngày lên kệ. Tập "mọi phim chưa có lượt xem" (471 phim ở val) lẫn cả phim chưa phát hành, khiến mọi phương pháp gần bằng 0, nên không dùng làm số chính.
- **Dò tham số:** 4 fold giả lạnh nằm hoàn toàn trong train (C1–C4: mốc 26/07, 16/07, 06/07, 26/06, mỗi fold 10 ngày). Lựa chọn cuối cùng làm trên val. Toàn bộ thử nghiệm ghi trong `results/coldstart/trials.jsonl`.
- **Khóa cấu hình** (`results/coldstart/locked_config.json`) rồi chạy test **một lần**.
- **Hàm chấm:** bản chép đúng `metrics()` của `mult_vae_trainval.py`. Đã tái lập Mult‑VAE cũ: Recall@10 12,87%, NDCG@10 0,09075.
- `val_full` = 66.747 user, hash `62c3145f…`. `test_full` = 66.623 user, hash `69344f1e…`. Cả 3.000 user `test3k` đều nằm trong `test_full`.

## 3. Thành phần

| | Cách tính | Ghi chú |
|---|---|---|
| Graph | 12.002 Film, 21.573 nút thuộc tính, 253.383 cạnh (Genre 57, Country 81, Director 2.140, Actor 7.490 (5 người đầu), Keyword 11.791, Decade 9, AgeRating 6) | Gộp thể loại trùng nghĩa, bỏ nhãn không phải thể loại; bỏ nút có df = 1 và nút quá phổ biến (đạo diễn/diễn viên > 150 phim, từ khóa > 600). IDF chỉ dùng metadata nên không lộ đáp án |
| M1 | Σ lịch sử (0,3+0,7·watched_pct) · Σ thuộc tính chung w_loại·idf, chia √n_thuộc_tính(phim) | Trọng số: đạo diễn 4, diễn viên 2, thể loại 1, từ khóa 1, quốc gia 0,5, thập niên 0,5, độ tuổi 0,25. Bộ trọng số dò trên fold cho fold rất cao nhưng val thấp hơn (0,103), nên giữ bộ khởi điểm |
| M2 | cosine giữa phim mới và hồ sơ user (tổng có trọng số các embedding phim đã xem) | `BAAI/bge-small-en-v1.5` thắng `multilingual-e5-small` (val 0,078 so với 0,062). **Phải trừ vector trung bình rồi chuẩn hóa lại**: embedding thô có cosine trung bình 0,77, làm vài phim "trung tâm" luôn đứng đầu (val chỉ 0,025) |
| Độ hot ước lượng | LightGBM dự đoán log(1+số người xem trong 10 ngày đầu) từ metadata và "độ nổi" của đạo diễn/diễn viên/từ khóa | Học trên các phim lên kệ ở các mốc hằng tuần trước (mốc cắt − 10 ngày) |
| M3 | PPR trên graph Film–thuộc tính, quay về 0,15, chia degree^0,5 | Thua M1 cả trên val lẫn test; không đưa vào bản chốt |
| Bộ xếp hạng học | LightGBM lambdarank / logistic trên mọi tín hiệu | Thua M1 trên val (0,053 / 0,082) do các fold khác nhau nhiều (fold C2 bị một phim áp đảo). Không dùng |
| **Bản chốt** | z(M1) + z(M2) + z(độ hot), z tính theo từng user trên các phim lên kệ | Trọng số 1 : 1 : 1, chọn trên val trong lưới 120 tổ hợp |

## 4. File

Mã (`prototype-kion/coldstart/`): `common.py` (dữ liệu, pha, cohort, hàm chấm), `features.py`, `popprior.py`, `embed.py`, `scorers.py`, `ppr.py`, `ranker.py`, `tune.py`, `member.py`, `blend.py`, `proxy_ensemble.py`, `final.py`, `check_repro.py`, `demo_assets.py`, `neo4j_coldstart.py`, `app_coldstart.py`, `sample_new_film.json`, `requirements-coldstart.txt`.

Kết quả (`prototype-kion/results/coldstart/`):
- `final/val_results.json`, `final/test_results.json`, `locked_config.json`, `trials.jsonl`.
- `export/`: `val_full_top100.npz`, `test_full_top100.npz`, `test3k_top100.npz` (top 100 **chỉ gồm phim lên kệ**; tuần test chỉ có 95 phim nên chứa đủ cả 95), `val15k_scores.npz`, `test3k_scores.npz` (`item_ids` = phim lên kệ; ghép với thành viên khác theo `item_id`).
- `proxy/`: top 100 của ensemble tạm EASE(λ = 2000) + 0,3·hot 7 ngày. **Chỉ dùng tạm** cho tới khi có file của Mult‑VAE/EASE/eSASRec. Khi có, chạy lại phần trộn với file thật.
- `cache/emb_bge.npy`, `cache/emb_e5.npy` (embedding 12.002 phim), `demo/` (dữ liệu nạp Neo4j và demo).

## 5. Neo4j và demo

- Dùng DBMS riêng `kion-coldstart` (bolt 7688). Script **từ chối** nạp vào database đang có `:Movie`, tức `kion-learning`.
- `neo4j_coldstart.py import | recommend <user> | parity | latency | add-film <json> | remove-film <id> | ppr-check`.
- Điểm trong Neo4j: M1 là **một câu Cypher meta-path**; embedding lưu trên nút `Film` kèm `VECTOR INDEX film_embedding`; độ hot là thuộc tính `pop_prior`. Bản sao công thức chạy ngoài Neo4j cho top 10 trùng 100% với bản Python trên 200 user (kiểm tra 12/12). Trên Neo4j thật cần chạy `parity` để xác nhận.
- Demo: user **972776** (đã xem The Avengers, Age of Ultron, Infinity War) nhận **Black Widow** (15359, 0 lượt xem trong Kion) ở vị trí #1. Trong 1.587 user có ít nhất 3 phim MCU, Black Widow đứng #1 cho 64% và lọt top 3 cho 83%. Với toàn bộ user, tỉ lệ đứng #1 chỉ 5%. User 705 (hay xem phim tình cảm) thấy Black Widow ở hạng 90.
- "Thêm phim Marvel mới" (`sample_new_film.json`, mô tả do dự án tự viết): tính embedding bge, nối vào các nút thuộc tính có sẵn, ước lượng độ hot bằng mô hình đã lưu, rồi đưa lên kệ ngay.

## 6. Giới hạn

- Danh sách chính chưa được lợi; giá trị của thành viên này nằm ở hàng "Phim mới" và bảng cold-only.
- Ensemble dùng để thử trộn là bản tạm EASE + hot. Kết luận k = 0 cần kiểm tra lại với ensemble thật.
- TMDB collection **không làm** sau khi đã chạy test, vì thêm thuộc tính mới lúc đó là đổi cấu hình sau khi xem test. Nếu muốn, có thể làm cho demo, không đưa vào số liệu.
- Kion không có ngày lên kệ, nên ngày xem đầu tiên chỉ là proxy.
