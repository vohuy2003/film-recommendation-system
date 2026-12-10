# Vì sao Recall@10 trên Kion chỉ khoảng 10–13% trong khi bài báo báo 20–30%?

**Ngày** 07/12/2026 · Thư mục `recall-investigation/` · Không sửa kết quả cũ trong `prototype-kion/results/`.

## Kết luận ngắn

Model và code **không hỏng**. Khoảng cách 10% so với 20–30% chủ yếu đến từ **giao thức chấm và bản chất dữ liệu Kion**, không phải từ model kém. Bằng chứng mạnh nhất: chính code EASE của đồ án (đạt 12,1% trên Kion) cho **Recall@10 32,6% trên MovieLens‑1M** khi chấm theo giao thức của bài Mult‑VAE, và cho **HR@10 71,5% ngay trên Kion** nếu chấm theo kiểu 100 phim âm lấy mẫu.

Tuy vậy có **một lỗi thiết kế thật, sửa được**: model chấm test chỉ học dữ liệu tới 04/08, bỏ qua 10 ngày validation (05–14/08). Chỉ riêng việc học lại trên train+val đã nâng EASE từ 12,1% lên 13,7%. Thêm tín hiệu "phim đang hot gần đây" lên 14,3%.

## Bảng bằng chứng chính

| Thí nghiệm | Dữ liệu / giao thức | Kết quả |
| --- | --- | ---: |
| EASE (λ=2000), code tái lập khớp bảng cũ | Kion, chia thời gian, xếp toàn kho 11.531 phim | Recall@10 **12,08%** (bảng cũ 12,08%) |
| Cùng EASE | ML‑1M, rating ≥4, giữ 750 user, 80/20 ngẫu nhiên (giao thức bài Mult‑VAE) | Recall@10 **32,6%**, Recall@20 35,6%, Precision@10 26,7% |
| Phổ biến | ML‑1M cùng giao thức | Recall@10 15,0% |
| EASE | ML‑1M, leave-one-out, **100 phim âm lấy mẫu** (giao thức NCF) | HR@10 **69,3%**, nhưng chỉ **10,8%** khi xếp toàn kho |
| EASE | **Kion**, 1 phim test, 100 phim âm lấy mẫu | HR@10 **71,5%**, toàn kho 12,2% |
| Phổ biến | Kion, 100 phim âm lấy mẫu | HR@10 **68,8%** |
| SASRec / BERT4Rec (bài ECIR 2026) | Kion, chia thời gian 80/20, lọc 5-core | Recall@10 **11,35% / 11,01%** |

Nguồn bài Kion: [Pre-trained LLMs Meet Sequential Recommenders, bảng 2](https://arxiv.org/html/2604.21536). Đội thắng cuộc thi Kion đạt MAP@10 0,122, baseline phổ biến 0,091 ([Petrov và cộng sự 2022](https://arxiv.org/abs/2209.00325)).

## Nguyên nhân, xếp theo mức ảnh hưởng

### 1. Giao thức chấm khác (ảnh hưởng lớn nhất, không phải lỗi)

- **Phim âm lấy mẫu.** Nhiều bài (NCF và các bài theo sau) chỉ xếp 1 phim đúng giữa 100 phim âm ngẫu nhiên. Phim ngẫu nhiên hầu hết là phim ít ai xem, nên đến phổ biến cũng đạt 69%. Trên Kion cùng EASE nhảy từ 12% lên 71%. Con số này đẹp nhưng bị phê phán là sai lệch ([Krichene & Rendle, KDD 2020](https://arxiv.org/abs/1912.02263)). Đồ án đang xếp toàn kho, là cách đúng và khó hơn.
- **Chia ngẫu nhiên thay vì chia thời gian.** Bài Mult‑VAE/EASE giấu ngẫu nhiên 20% phim của mỗi người. Phim bị giấu có cùng "gu" và cùng thời kỳ với phim còn lại, và mỗi người có trung bình 18 phim cần đoán trên ML‑1M. Đồ án dự đoán **tuần tương lai**, gồm cả phim mới ra và thói quen thay đổi.
- **Mẫu số Recall.** Với `min(K,|R|)`, người có nhiều phim test dễ đạt điểm cao. Trên ML‑1M Recall@10 cũ là 20,3% nhưng mới là 32,6%. Trên Kion chênh lệch không đáng kể (12,87% → 13,00%) vì ít người có trên 10 phim test.
- **K khác nhau.** Nhiều bài báo Recall@20 hoặc @50. Trên Kion, EASE train+val có Recall@20 20,1%, @50 31,2%, @100 41,4%.

### 2. Bản chất dữ liệu Kion (không sửa được, cần giải thích trong báo cáo)

- Cohort test: **45% người chỉ có 1 phim test**, trung vị 2, trung bình 3,0. Khi đó Recall gần như bằng "có trúng hay không". Precision@10 trần lý thuyết chỉ khoảng 27%.
- Lịch sử ngắn: trung vị 9 phim train mỗi người trong cohort, toàn tập trung bình 5,2.
- Phim phổ biến chi phối: phổ biến toàn thời gian đã đạt 9,3%. Các model gợi ý 79–99% phim thuộc top 100.
- Ngoài cohort: 49% người xuất hiện trong test không có lịch sử train, 13,6% có 1–2 phim, 7,1% lượt xem test là phim chưa có trong kho train. Các nhóm này bị loại nên không kéo điểm xuống, nhưng phải nói rõ phạm vi đo.

### 3. Bỏ qua 10 ngày validation khi chấm test (lỗi thiết kế, sửa được)

`lightgcn_data.read_kion` dùng `train_mask = dates < 2021-08-05` cho mọi model, kể cả khi chấm test 15–22/08. Lịch sử 10 ngày gần nhất của người dùng và các phim mới nổi trong 05–14/08 không được dùng. Đây là chỗ khác biệt so với thực hành chuẩn (chọn tham số trên val, sau đó học lại trên train+val rồi chấm test).

| Phương pháp | Recall@10 (mẫu số min) | NDCG@10 | HR@10 |
| --- | ---: | ---: | ---: |
| EASE chỉ train | 12,19% | 0,0865 | 23,1% |
| **EASE train+val** | **13,87%** | **0,0989** | 26,5% |
| EASE train+val + phổ biến tuần val (trọng số 0,3, chưa tinh chỉnh) | **14,46%** | **0,1018** | 27,5% |
| Phổ biến chỉ tính tuần val, không học gì | 14,43% | 0,1016 | 25,1% |
| Mult‑VAE train+val (cấu hình cũ, chạy CPU, mới 2/8 epoch) | 13,72% (Recall cũ 13,57%, bảng cũ 12,87%) | chưa đo | 26,0% |

Điều đáng chú ý: **chỉ đếm phim được xem nhiều nhất tuần gần nhất đã vượt tất cả model trong bảng cũ**. Đây là đặc điểm quen thuộc của dữ liệu streaming, cũng là bài học của cuộc thi Kion.

### 4. Thiếu tín hiệu thời gian gần (sửa được)

Phổ biến 7 ngày cuối train đạt 11,7% so với 9,3% của phổ biến toàn thời gian. Các model hiện coi một lượt xem tháng 3 và một lượt xem tháng 8 như nhau.

### 5. Tinh chỉnh siêu tham số còn hẹp (ảnh hưởng nhỏ hơn)

- EASE chọn λ=2000, đúng biên trên của lưới (100/500/2000) nên giá trị tốt nhất có thể còn lớn hơn.
- Mult‑VAE dùng hidden 200, latent 64, chỉ 8 epoch. Bài gốc dùng 600‑200 và huấn luyện lâu hơn nhiều. Chỉ thử 2 mức dropout.

### 6. Rò rỉ dữ liệu và lỗi chấm: không tìm thấy

- Tái lập độc lập EASE và phổ biến cho số trùng bảng cũ (12,08%, 9,32%), cohort 3.000 người khớp.
- Kion chỉ có 1 bản ghi cho mỗi cặp người–phim nên phim test không thể nằm trong train. Lọc phim đã xem đúng, xếp toàn kho, NDCG đúng định nghĩa.

## Đề xuất tối ưu, theo thứ tự nên làm

1. **Học lại trên train+val trước khi chấm test** cho cả 6 model, giữ nguyên cấu hình đã chọn trên val. Dự kiến +1,5 đến +2 điểm Recall@10. Báo rõ đây là giao thức v2.
2. **Thêm tín hiệu thời gian:** trọng số giảm dần theo tuổi tương tác khi học (ví dụ nửa chu kỳ 14–30 ngày), hoặc trộn điểm model với phổ biến tuần gần nhất, tinh chỉnh trọng số trên val. Dự kiến lên ~14,5%.
3. **Mở rộng lưới tham số:** EASE λ ∈ {2000, 5000, 10000, 20000}; Mult‑VAE hidden 600, latent 200, 30–50 epoch với early stopping; thử RecVAE.
4. **Thử mô hình tuần tự** (SASRec / eSASRec), vốn là hướng tốt nhất đã công bố trên Kion.
5. **Báo cáo đủ chỉ số:** Recall@10/@20/@50, NDCG@10, HR@10, Precision@10, kèm baseline phổ biến tuần gần nhất. Thêm một bảng phụ trên ML‑1M theo giao thức bài báo để chứng minh cài đặt đúng (EASE 32,6%), giải thích rằng Kion chia thời gian vốn chỉ ở mức ~11–15%.
6. Không dùng HR@10 lấy mẫu 100 phim âm làm số chính, chỉ dùng để giải thích vì sao các bài báo cho số cao.

## Tệp trong thư mục này

- `kion_diag.py` → `kion_diag_pop.json`, `kion_diag_ease_tv.json`: phân tích cohort, phổ biến theo cửa sổ thời gian, EASE train và train+val.
- `ml1m_diag.py` → `ml1m_diag.json`: EASE và phổ biến trên ML‑1M theo giao thức Mult‑VAE và NCF.
- `kion_sampled.py` → `kion_sampled.json`: HR@10 lấy mẫu 100 phim âm so với toàn kho trên Kion.
- `kion_multvae_trainval.py`: Mult‑VAE train-only và train+val, dùng GPU nếu có, đọc trực tiếp `data/kion-learning/data_en.zip`.
- Các script phân tích ở trên chạy trên máy phân tích với đường dẫn cố định (`/home/user/...`). Đổi đường dẫn đầu tệp nếu muốn chạy lại trên Windows.
- `_transfer/` là bản chia nhỏ tạm của `data_en.zip`, xóa được.
