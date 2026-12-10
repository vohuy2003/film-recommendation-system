# Ghi chú Recall@K và Precision@K cho lần đánh giá tiếp theo

Quyết định cho đồ án GR2 là dùng Recall@K với mẫu số giới hạn theo cách tính trong bài Mult‑VAE. Công thức áp dụng cho mọi phương pháp được so sánh trên Kion. **Trạng thái hiện tại** là đã thống nhất định nghĩa, chờ tính lại các kết quả.

## Công thức Recall@K

Với người dùng $u$, gọi $R_u$ là tập phim hợp lệ mà người đó thực sự xem trong tập test và $L_{u,K}$ là tập phim trong $K$ vị trí đầu của danh sách gợi ý.

$$
\operatorname{Recall@K}(u) = \frac{|L_{u,K} \cap R_u|}{\min(K, |R_u|)}
$$

- Tính riêng từng người dùng có ít nhất một phim hợp lệ trong tập test, sau đó lấy trung bình các điểm với trọng số bằng nhau giữa người dùng.
- Với Kion, xác định phim hợp lệ theo kho ứng viên và bộ lọc đã dùng trong phép đánh giá. Khi báo cáo cả hai tiêu chí, tính riêng cho lượt xem và cho lượt xem đạt ít nhất 50%. Tập $R_u$ và điều kiện có ít nhất một phim hợp lệ được xác định riêng theo từng tiêu chí.
- Mã đánh giá hiện tại có phép chia số phim trúng cho toàn bộ số phim hợp lệ. Khi báo cáo lần tính mới, ghi rõ mẫu số `min(K, số phim hợp lệ)` và ghi phiên bản công thức bên cạnh kết quả cũ để người đọc phân biệt các lần chấm. [Mã đánh giá hiện tại](evaluate.py)

## Ví dụ với K = 10

| Số phim hợp lệ mà người dùng đã xem trong tập test | Số phim trúng trong top 10 | Recall@10 |
| --- | ---: | ---: |
| 3 | 2 | 2 / min(10, 3) = 66,7% |
| 69 | 10 | 10 / min(10, 69) = 100% |

## Đề xuất bổ sung Precision@K

Precision@K đo tỷ lệ phim gợi ý đúng trong $K$ vị trí đầu. Dùng cùng tập phim hợp lệ $R_u$ và cùng danh sách gợi ý $L_{u,K}$ đã định nghĩa ở trên.

$$
\operatorname{Precision@K}(u) = \frac{|L_{u,K} \cap R_u|}{K}
$$

Ví dụ, nếu người dùng thực sự xem 3 phim trong 10 phim được gợi ý đầu tiên, Precision@10 của người đó là $3/10 = 30\%$.

Tính Precision@K riêng cho từng người dùng trong nhóm được đánh giá, sau đó lấy trung bình với trọng số bằng nhau. Khi báo cáo cả hai tiêu chí của Kion, dùng cùng nhóm người dùng và cách xác định phim đúng như Recall@K tương ứng với từng tiêu chí.

**Trạng thái**: Đã ghi nhận đề xuất để áp dụng ở lần đánh giá sau.

## Nguồn cho Recall@K

Phần mô tả trong mục 4.2 của bài *Variational Autoencoders for Collaborative Filtering* (Liang và cộng sự, WWW 2018) lấy giá trị nhỏ hơn giữa ngưỡng xếp hạng và số mục liên quan của người dùng. Hàm `Recall_at_k_batch` trong mã của tác giả dùng `np.minimum(k, X_true_binary.sum(axis=1))`. [Bài báo, mục 4.2](https://arxiv.org/html/1802.05814#S4.SS2) · [Mã đánh giá của tác giả](https://github.com/dawenl/vae_cf/blob/master/VAE_ML20M_WWW2018.ipynb)
