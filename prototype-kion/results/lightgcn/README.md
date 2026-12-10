# LightGCN trên Kion

Chạy tại thư mục gốc của workspace bằng PowerShell. Lần chạy sử dụng môi trường Conda `dl` có sẵn với Python 3.11.16, PyTorch 2.14.0+cpu, NumPy 2.4.6 và pandas 3.0.6.

```powershell
& "$env:USERPROFILE\miniconda3\envs\dl\python.exe" -B -u prototype-kion/lightgcn.py --device cpu
```

Nếu cần chuẩn bị môi trường tương đương với Python 3.11, tạo venv riêng và cài CPU wheel vào đó.

```powershell
py -3.11 -m venv .\prototype-kion\results\lightgcn\.venv
$lightgcnPython = ".\prototype-kion\results\lightgcn\.venv\Scripts\python.exe"
& $lightgcnPython -m pip install numpy==2.4.6 pandas==3.0.6
& $lightgcnPython -m pip install torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $lightgcnPython -B -u prototype-kion/lightgcn.py --device cpu
```

## Giao thức

- Đồ thị hai phía dùng toàn bộ 3.341.444 cạnh user–film trong train đến hết 04/08/2021. LightGCN lan truyền tuyến tính trên ma trận kề chuẩn hóa theo bậc hai đầu, lấy trung bình embedding từ lớp 0 đến lớp 2 rồi chấm điểm bằng tích vô hướng. Adam tối ưu BPR và L2 trên embedding ban đầu của từng bộ ba. Mỗi epoch duyệt toàn bộ cạnh train theo thứ tự xáo trộn và lấy một phim âm đồng đều từ kho phim train đã lọc lịch sử của user. [Bài báo LightGCN](https://arxiv.org/abs/2002.02126).
- Validation là 05–14/08/2021 và test từ 15/08/2021. Mỗi tập dùng tối đa 3.000 user có ít nhất 3 tương tác train và một lượt xem trong kỳ tương ứng thuộc catalog train. Mã sắp ID đủ điều kiện trước khi lấy mẫu ngẫu nhiên không hoàn lại với NumPy `default_rng(42)` cho từng tập, rồi sắp lại ID đã chọn.
- Cả LightGCN lẫn baseline độ phổ biến xếp hạng cùng 11.531 phim trong train, lọc các phim đã xem trong train. Recall@10 và NDCG@10 lấy trung bình trên user có positive tương ứng. Nhãn xem sâu dùng `watched_pct >= 50`. Chọn epoch theo NDCG@10 của nhãn lượt xem trên validation, ưu tiên epoch sớm nhất nếu bằng điểm. Chỉ chấm LightGCN trên test sau bước chọn.
- `last_watch_dt` là ngày xem gần nhất của một cặp user–film. Kết quả đo khả năng xếp hạng theo bản ghi đó. Thước đo xem sâu phản ánh mức độ xem.

## Hợp đồng artifact

`metrics.json` chứa phiên bản môi trường, cấu hình, seed, số lượng user và tương tác, thời gian, lịch sử validation theo epoch và kết quả từ checkpoint được chọn. `artifact_sha256` dùng để đối chiếu file NPZ của lần chạy đó.

Đọc `embeddings.npz` với `np.load(path, allow_pickle=False)`. Các mảng `user_ids` và `item_ids` lưu ID Kion gốc dưới dạng `int64`, tăng dần và duy nhất. Hàng tương ứng trong `user_embeddings` và `item_embeddings` là vector `float32` đã lan truyền của epoch được chọn. Phép đo dùng `item_embeddings @ user_embeddings[user_row]`. Khi kết hợp với điểm thể loại, tra bằng ID phim Kion rồi lọc phim đã xem trong train và các phim đã tương tác của hồ sơ hiện tại. User hoặc phim vắng mặt cần đi qua nhánh fallback của ứng dụng.

`validation_user_ids` và `test_user_ids` là ID Kion tăng dần của hai cohort để tái lập phép đo hoặc chọn trọng số kết hợp bằng validation.

## Lần chạy đã kiểm chứng

Ngày 25/11/2026, LightGCN chạy đủ 18 epoch trên CPU trong 608,9 giây với 4 luồng, seed 42, 16 chiều, 2 lớp và batch 65.536. Validation chọn epoch 16.

| Tập | Nhãn | User | Recall@10 | NDCG@10 |
|---|---|---:|---:|---:|
| Validation | Lượt xem | 3.000 | 0,10855 | 0,08332 |
| Validation | Xem ≥50% | 1.828 | 0,13518 | 0,09655 |
| Test | Lượt xem | 3.000 | 0,10724 | 0,08126 |
| Test | Xem ≥50% | 1.764 | 0,12549 | 0,09249 |

Đối chiếu bằng các hàm của `evaluate.py` cho thấy ID cohort và catalog khớp từng phần tử. Baseline độ phổ biến khớp chính xác `results/evaluation.json` ở cả hai tập. Chấm lại bằng NPZ tái lập cả bốn cặp số đo trong bảng. Trên test, NDCG@10 lượt xem của độ phổ biến là 0,07067 và của thể loại kết hợp độ phổ biến là 0,07425.

Kết quả hiện có dùng một cấu hình CPU và một seed. CUDA, nhiều seed và fallback cho hồ sơ mới chưa được kiểm chứng trong phép thử này.
