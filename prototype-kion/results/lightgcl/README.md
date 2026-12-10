# LightGCL trên Kion

## Biến thể

LightGCL dùng loss của [HKUDS nhánh main, commit 5590453](https://github.com/HKUDS/LightGCL/blob/5590453ad86782f58017e58d0b698d7f32175be3/model.py#L48-L98), với dropout cố định bằng 0. SVD ngẫu nhiên chạy một lần trên ma trận thưa chuẩn hóa từ train. Nhánh SVD cộng embedding lớp 0 và các lớp lan truyền từ embedding cục bộ của lớp trước. Vì phép lan truyền này tuyến tính, có thể cộng đầu vào cục bộ của các lớp trước rồi chỉ tính những hàng SVD cần dùng. BPR dùng biểu thức `softplus` ổn định cho cùng hàm mục tiêu logistic. Điểm gợi ý là tích vô hướng của tổng các embedding cục bộ, tính lại từ checkpoint.

- `--anchor-budget 0` dùng mọi lượt neo trong batch, gồm (B) lượt user và (2B) lượt phim. Gộp ID lặp với trọng số là số lần xuất hiện. Phép tính chia khối cho log-sum-exp với epsilon và cho backward, giữ mẫu số toàn bộ nút cùng loại và giữ chặn điểm dương `[-5, 5]`.
- `--anchor-budget 32` lấy mẫu đều 32 **lượt neo** không hoàn lại riêng cho user và phim mỗi bước, hoặc lấy hết nếu có ít hơn 32. Mỗi lượt đã chọn vẫn so với **toàn bộ** nút cùng loại. Đây là ước lượng không chệch cho trung bình loss đối chiếu của batch tại tham số cố định, với gradient ngẫu nhiên khác chế độ mọi neo. BPR vẫn dùng mọi cạnh của epoch. Kết quả gắn nhãn `sampled-anchors-all-node`.
- `--lambda-cl 0` bỏ SVD và loss đối chiếu, giữ nguyên kiến trúc gợi ý, BPR và L2. Chạy thành đối chứng riêng, cùng seed, batch và số bước tối đa.

Các lệnh đọc Kion dùng chung `read_kion(DATA)` và kiểm tra ID cohort bằng mã băm đã lưu trong [chẩn đoán LightGCN](../lightgcn_diagnosis/trial_d32.json). Chỉ dùng train để lập đồ thị, lấy phim âm và tính độ phổ biến. Chấm cùng catalog và lịch sử với hai baseline, phá hòa theo độ phổ biến train giảm dần rồi ID tăng dần. `fit` chỉ xếp hạng validation và chọn NDCG@10 lượt xem cao nhất. Khi hòa, giữ epoch sớm nhất trong cấu hình và cấu hình được liệt kê trước trong lệnh. `test` yêu cầu quyết định đã lưu và xác minh mã băm checkpoint.

## Kiểm thử và đo tài nguyên

Chạy từ thư mục gốc workspace. Mỗi tên `--run` mới tạo một thư mục riêng dưới `prototype-kion/results/lightgcl/`.

```powershell
$lightgclPython = Join-Path $env:USERPROFILE 'miniconda3/envs/dl/python.exe'
& $lightgclPython -B -u prototype-kion/lightgcl.py toy --threads 2
& $lightgclPython -B -u prototype-kion/lightgcl.py smoke --run smoke_recheck --threads 2
```

`toy` kiểm điểm, loss, gradient, bước Adam, epsilon, phim ngoài batch và tắt đối chiếu. `smoke` tạo bộ dữ liệu **tổng hợp** trong bộ nhớ, kiểm train-only SVD và phá hòa, chọn mô hình trên validation, mở checkpoint để chấm test, kiểm hợp đồng hai NPZ và đối chiếu Recall/NDCG với trình chấm có sẵn. Các NPZ trong những thư mục bắt đầu bằng `smoke_` là đầu ra kiểm thử.

Kết quả đã chạy trên CPU: sai khác gradient tuyệt đối tối đa là `1,33e-15` với FP64 và `4,77e-7` với FP32. Điểm và loss khớp trên đồ thị thử. [Lần chạy tổng hợp](smoke_verified_s42/smoke.json) dùng 8 user, 16 phim và 32 cạnh train. Mã băm hai cohort Kion cũng khớp từng tập ID trong artifact LightGCN gốc. Profile kích thước Kion thật, CUDA và kết quả Kion đang chờ lượt tài nguyên.

Khi General cấp lượt tài nguyên, đo Kion thật bằng tối đa ba batch cho mỗi lệnh. Mỗi lệnh báo riêng thời gian tạo đồ thị, SVD, forward, backward, Adam, RSS đỉnh và VRAM đỉnh nếu có CUDA. `profile` không chấm validation/test và không xuất checkpoint.

```powershell
& $lightgclPython -B -u prototype-kion/lightgcl.py profile --run profile_cpu_sampled --device cpu --threads 4 --batches 3 --dimensions 16 --batch-size 65536 --anchor-budget 32 --query-block 64
& $lightgclPython -B -u prototype-kion/lightgcl.py profile --run profile_cpu_exact --device cpu --threads 4 --batches 1 --dimensions 16 --batch-size 4096 --anchor-budget 0 --query-block 64
```

Với môi trường PyTorch có CUDA đã được General chọn, đổi đường dẫn Python, tên run và dùng `--device cuda`. SVD vẫn tính trên CPU, chỉ chuyển các nhân tử sang GPU. Với VRAM 4 GiB, đo chế độ 32 neo trước và kiểm cả `cuda_allocated_peak_bytes` lẫn `cuda_reserved_peak_bytes`. Giảm `--query-block` hoặc `--candidate-block` nếu cần giảm bộ nhớ tạm, vẫn giữ cùng hàm mục tiêu. RSS đỉnh tính từ đầu tiến trình. Khi RAM khả dụng thấp, chạy từng tiến trình và đo một batch trước. Môi trường `dl` ở lượt kiểm thử là PyTorch CPU 2.14.0.

## Chạy và xuất kết quả

Ví dụ dưới đây là ngân sách CPU khởi điểm sau khi có số đo profile. Batch 65.536 cho 51 bước mỗi epoch và dùng cùng lịch duyệt toàn bộ cạnh cho đối chứng. Đổi kích thước batch là đổi lịch tối ưu, nên giữ cố định trong cặp so sánh.

```powershell
& $lightgclPython -B -u prototype-kion/lightgcl.py fit --run kion_sampled_s42 --device cpu --dimensions 16 --batch-size 65536 --anchor-budget 32 --query-block 64 --lambda-cl 0.02 0.2 --epochs 5 --patience 5 --seed 42
& $lightgclPython -B -u prototype-kion/lightgcl.py fit --run kion_cl_off_s42 --device cpu --dimensions 16 --batch-size 65536 --query-block 64 --lambda-cl 0 --epochs 5 --patience 5 --seed 42
```

Dùng cùng seed và ngân sách bước khi dò nhiệt độ hoặc hạng SVD. So `selection.json` của các cấu hình bằng validation, sau đó chốt tên run LightGCL trước khi gọi `test`. Đối chứng CL-off có quyết định riêng. Khi chạy GPU, dùng cùng thiết bị cho fit và test.

```powershell
& $lightgclPython -B -u prototype-kion/lightgcl.py test --run kion_sampled_s42 --device cpu
& $lightgclPython -B -u prototype-kion/lightgcl.py test --run kion_cl_off_s42 --device cpu
```

- `preparation.json` lưu cấu hình dự kiến, môi trường, mã băm đầu vào, thời gian và bộ nhớ chuẩn bị. `trial_XX/trial.json` lưu số bước, loss, thời gian, bộ nhớ và chỉ số validation từng epoch.
- `selection.json` lưu lựa chọn và mã băm checkpoint. `validation_top10.npz` và `test_top10.npz` chứa đúng hai mảng `int64`: `user_ids` theo thứ tự `train.user_ids[split.user_rows]` và `recommendations` là (N\times10) ID phim Kion gốc theo thứ tự xếp hạng. Mở với `np.load(..., allow_pickle=False)`.
- `test.json` lưu Recall@10 và NDCG@10 lượt xem cùng nhãn xem sâu, toàn bộ cohort và các nhóm 3–5, 6–10, 11+. Số cặp đúng ngoài top 100 và đóng góp Recall/NDCG dùng mẫu số gốc. Độ phủ được lưu riêng.
