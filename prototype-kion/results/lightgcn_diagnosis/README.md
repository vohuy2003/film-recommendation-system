# Chẩn đoán LightGCN trên Kion

Graduation Research 2 · 26/11/2026

## Cài đặt và phép đo

**Chưa phát hiện lỗi trong những thành phần đã kiểm tra.** Đồ thị hai phía là nhị phân, chuẩn hóa đối xứng theo bậc và lan truyền tuyến tính. Điểm xếp hạng lấy tích vô hướng sau khi lấy trung bình embedding từ lớp 0 đến lớp cuối. BPR dùng `softplus(score âm - score dương)`, phạt L2 trên embedding lớp 0 của bộ ba, lấy phim âm đồng đều từ kho train sau khi loại phim người dùng đã xem trong train. Các chi tiết này phù hợp với mục 3 của bài gốc và công thức loss trong mã PyTorch công bố kèm bài. [Xiangnan He, Kuan Deng, Xiang Wang, Yan Li, Yongdong Zhang và Meng Wang, SIGIR 2020](https://arxiv.org/html/2002.02126), [mã PyTorch của Jianbai Ye](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/model.py).

Trên đồ thị nhỏ có bậc khác nhau, cài đặt CSR tự tính gradient khớp với đồ thị dựng độc lập bằng ma trận đặc và autograd PyTorch chuẩn cho 1, 2 và 3 lớp. Sai khác tuyệt đối lớn nhất là 1,99 × 10⁻⁸ cho ma trận kề, 4,25 × 10⁻⁹ cho embedding, 4,77 × 10⁻¹⁰ cho gradient của loss và 4,19 × 10⁻⁸ cho phép lan truyền vector gradient thử. Thử 36.000 lượt lấy phim âm trên ba hồ sơ nhỏ, không gặp phim đã xem. Mỗi cạnh dương được duyệt một lần trong một epoch thử. [Kết quả kiểm tra](audit.json).

**Cùng dữ liệu, cùng xếp hạng.** Đọc lại dữ liệu bằng `evaluate.py` và đối chiếu từng cạnh trong 3.341.444 cạnh train đến hết 04/08/2021. Validation là 05–14/08, test 15–22/08. Mỗi tập có đúng cùng 3.000 ID với so sánh ItemKNN cho nhóm từ 3 tương tác, cùng kho 11.531 phim, cùng phim đúng và cùng lịch sử được lọc. Trình chấm cũ của LightGCN phá hòa theo thứ tự sắp xếp NumPy. Khi thay bằng quy tắc chung của ItemKNN (độ phổ biến train giảm dần, rồi ID phim tăng dần), **0/3.000** danh sách top 10 đổi ở mỗi tập. Chấm lại embedding gốc và artifact ItemKNN tái lập các số sau.

| Tập | LightGCN 16 chiều Recall@10 / NDCG@10 | ItemKNN Recall@10 / NDCG@10 |
|---|---:|---:|
| Validation | 0,10855 / 0,08332 | 0,13161 / 0,09584 |
| Test | 0,10724 / 0,08126 | 0,11837 / 0,08673 |

## Khoảng cách tập trung ở đâu?

NDCG@10 lượt xem theo số phim train. Mỗi ô điểm ghi LightGCN 16 chiều / ItemKNN.

| Số phim train | User validation | Điểm validation | User test | Điểm test |
|---|---:|---:|---:|---:|
| 3–5 | 953 | 0,11110 / 0,11282 | 914 | 0,11306 / 0,10661 |
| 6–10 | 795 | 0,08637 / 0,09935 | 767 | 0,07492 / 0,08314 |
| 11+ | 1.252 | 0,06024 / 0,08067 | 1.319 | 0,06290 / 0,07505 |

Nhóm 11+ đóng góp khoảng +0,00534 vào chênh lệch NDCG@10 test toàn cohort theo hướng ItemKNN. Nhóm 6–10 đóng góp +0,00210, còn nhóm 3–5 đóng góp −0,00196. Lợi thế của LightGCN ở nhóm 3–5 đổi dấu giữa validation và test, nên phép đo này chưa cho căn cứ chọn riêng LightGCN cho nhóm đó. [Số đo đầy đủ, gồm Recall@10 và nhãn xem từ 50%](audit.json).

Trong grid ItemKNN, giữ 120 hàng xóm và tăng shrink từ 0 lên 100 nâng NDCG@10 validation nhóm 3+ từ 0,09351 lên 0,09584. Giảm trọng số cho các cặp ít người đồng xem có ích ở cấu hình này. Ngay cả mốc shrink 0 vẫn cao hơn LightGCN 16 chiều trên validation. [Grid ItemKNN](../evaluation_comparison.json).

## Thử riêng số chiều 16 → 32

Giữ 2 lớp, seed 42, cùng dữ liệu và bộ lấy mẫu, learning rate 0,005, L2 0,0001, batch 65.536, 51 bước Adam mỗi epoch, tối đa 18 epoch và kiên nhẫn 4 epoch. Bản 16 chiều gốc chọn epoch 16 sau 18 epoch (918 bước). Bản 32 chiều chọn epoch 10 (510 bước) và dừng ở epoch 14 (714 bước, 739 giây). Cùng tại epoch 10, validation NDCG@10 của 16 và 32 chiều lần lượt là 0,07596 và 0,08473. Máy có RTX 3050 Ti Laptop 4 GiB, môi trường `dl` có PyTorch 2.14.0+cpu nên thử nghiệm dùng CPU 4 luồng.

| Cấu hình | Recall@10 validation | NDCG@10 validation | Recall@10 test | NDCG@10 test |
|---|---:|---:|---:|---:|
| LightGCN 16 chiều, epoch 16 | 0,10855 | 0,08332 | 0,10724 | 0,08126 |
| LightGCN 32 chiều, epoch 10 | 0,10798 | 0,08473 | 0,10972 | 0,08390 |
| ItemKNN | 0,13161 | 0,09584 | 0,11837 | 0,08673 |

Chọn 32 chiều theo validation NDCG@10 rồi mới chấm checkpoint mới trên test. NDCG@10 tăng +0,00140 trên validation và +0,00265 trên test, còn Recall@10 validation giảm nhẹ. Chênh lệch test với ItemKNN giảm từ 0,00548 còn **0,00283**. Ở nhóm 3–5, bản 32 chiều đạt 0,11476 so với 0,10661 của ItemKNN trên test, trong khi validation là 0,10795 so với 0,11282. [Lịch sử từng epoch](trial_d32.json), [quyết định trước test](selection.json), [kết quả theo nhóm và nhãn xem sâu](test_selected.json).

## Đóng góp của phim ít phổ biến hơn

Trên test, phim thuộc 100 phim phổ biến nhất trong train chiếm 98,56% vị trí gợi ý của LightGCN 16 chiều, 98,92% của bản 32 chiều và 87,76% của ItemKNN. Tách NDCG@10 theo hai phần, giữ thứ hạng và mẫu số gốc, bản 32 chiều có đóng góp từ nhóm top 100 cao hơn ItemKNN (0,08368 so với 0,07936). ItemKNN bù nhiều hơn ở phim ngoài top 100 (0,00737 so với 0,00022). Đây là nguồn chênh lệch trực tiếp của bảng điểm trong lần chạy này. Tăng số chiều cải thiện cách xếp hạng chủ yếu ở phim phổ biến. [Phân rã Recall và NDCG](ranking_diagnostics.json).

## Khác biệt cấu hình và giả thuyết

- Bài gốc thử 64 chiều, khởi tạo Xavier, learning rate 0,001, batch 1.024 hoặc 2.048 tùy bộ dữ liệu và thử 1–4 lớp. Kion dùng khởi tạo chuẩn độ lệch 0,1 như mã PyTorch đã công bố, learning rate 0,005, batch 65.536 và 51 bước Adam/epoch. Cấu hình cũ có một lựa chọn số chiều và số lớp, chọn checkpoint qua 18 epoch. ItemKNN chọn trong bốn cấu hình theo validation gộp ba nhóm. Những khác biệt này làm kết luận phụ thuộc ngân sách dò cấu hình. [Bài gốc, mục 4.1.2](https://arxiv.org/html/2002.02126#S4.SS1.SSS2).
- Duyệt đều theo cạnh khiến 74.670 người có từ 11 phim trở lên chiếm 11,6% người dùng train và 52,4% bộ ba dương trong mỗi epoch. Mã tham khảo lấy người dùng gần đều nhau, rồi chọn phim dương từ lịch sử của họ. Đây là trọng số huấn luyện khác nhau. Tác động của nó lên chênh lệch xếp hạng cần một đối chứng riêng. [Sampler PyTorch](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/utils.py#L49-L91), [sampler C++](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/sources/sampling.cpp#L25-L51).

**Lựa chọn cho app** vẫn là ItemKNN ở nhánh từ 3 phim trở lên. Kết quả dùng một seed huấn luyện và một phép chia thời gian. Các yếu tố cần thử riêng là lấy mẫu đều theo người dùng, kích thước batch và ngân sách bước tối ưu, hoặc số lớp. Chưa xác định yếu tố nào gây tập trung vào phim phổ biến. Cần kiểm tra thêm seed trước khi coi lợi ích 32 chiều là ổn định.

## Thử dùng tỷ lệ xem khi huấn luyện LightGCN

Giữ cấu hình 32 chiều và cùng 3.341.444 bản ghi huấn luyện. Mỗi lượt xem được gán trọng số từ 0,2 đến 1 theo tỷ lệ đã xem, rồi chia cho trọng số trung bình của tập huấn luyện. Trọng số chỉ nhân với phần mất mát xếp hạng của lượt xem. Ma trận đồ thị, cách lấy mẫu phim âm và hệ số phạt giữ theo thử nghiệm 32 chiều trước đó.

| Kết quả | LightGCN 32 chiều | LightGCN 32 chiều có trọng số |
|---|---:|---:|
| NDCG@10 trên validation | 0,08473 | 0,08519 |
| Recall@10 trên test | 0,10972 | 0,10583 |
| NDCG@10 trên test | 0,08390 | 0,08293 |
| NDCG@10 trên test với nhãn xem từ 50% | 0,09436 | 0,09277 |

Chạy 13 epoch trên CPU, chọn epoch 9 theo NDCG@10 validation rồi mới chấm test. Mỗi cột dùng cùng ID người dùng và kho phim. Cách gán trọng số này cho điểm test thấp hơn cấu hình đối chứng ở cả hai nhãn xem. [Lịch sử huấn luyện](trial_d32_watch_weighted.json) · [Kết quả chấm](test_d32_watch_weighted.json).

Chấm lại hai tệp embedding cho kết quả khớp với bảng. Bootstrap cặp theo người dùng (10.000 lần, seed 42) cho chênh lệch NDCG@10 lượt xem có trọng số trừ đối chứng là −0,00097, khoảng tin cậy 95% từ −0,00401 đến +0,00211. Trên 3.000 danh sách test, số phim khác nhau xuất hiện giảm từ 194 xuống 161. Tỷ lệ vị trí thuộc 100 phim phổ biến nhất tăng từ 98,92% lên 99,22%.

Để chạy lại, dùng cùng môi trường Python bên dưới và truyền lần lượt hai giai đoạn `train-watch` và `test-watch` cho `lightgcn_diagnosis.py`. Các giai đoạn này ghi checkpoint và kết quả có hậu tố `d32_watch_weighted`.

## Chạy lại

Từ thư mục gốc trong PowerShell, dùng môi trường Conda `dl` hiện có. [Mã kiểm tra và huấn luyện](../../lightgcn_diagnosis.py).

```powershell
$diagnosisPython = "$env:USERPROFILE\miniconda3\envs\dl\python.exe"
foreach ($stage in 'audit', 'train', 'select-test', 'profile') {
    & $diagnosisPython -B -u prototype-kion/lightgcn_diagnosis.py $stage
    if ($LASTEXITCODE -ne 0) { throw "LightGCN diagnosis failed at $stage" }
}
```

`embeddings_d32.npz` lưu embedding đã lan truyền của epoch 10 theo ID Kion gốc. `audit.json` giữ mã băm của dữ liệu, cohort và kết quả gốc để đối chiếu ở các bước sau.
