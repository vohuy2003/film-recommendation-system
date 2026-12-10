# Prototype Kion: gợi ý phim và đánh giá

## Có gì trong thư mục này

- `neo4j_demo.py`: nạp mẫu Kion vào Neo4j bằng `MERGE`, kiểm tra số nút/cạnh, gợi ý và ghi thao tác mở phim/Yêu thích.
- `app_neo4j.py`: giao diện demo dùng **Neo4j thật** qua Python Driver. Cần bật instance `kion-learning`.
- `neo4j.cypher`: các truy vấn Cypher để kiểm tra và quan sát một đường gợi ý trực tiếp trong Neo4j Query.
- `evaluate.py`: thí nghiệm offline trên **Kion đầy đủ**, chỉ giữ nội dung loại `film`; so sánh độ phổ biến, thể loại và ItemKNN. Phép đo chạy độc lập với Neo4j.
- `app.py`: giao diện xem trước từ hai CSV mẫu khi chưa bật Neo4j. Các thao tác của bản này chỉ nằm trong phiên trình duyệt.
- `results/evaluation.json`: số đo baseline ban đầu dùng để đối chiếu. `results/evaluation_comparison.json` lưu phép so sánh mở rộng, còn `results/itemknn_neighbors.npz` cung cấp hàng xóm cho demo.

## Cài và chạy trên Windows PowerShell

Tại thư mục gốc `D:\KING\IT\2026.1\Graduation Research 2`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r prototype-kion\requirements.txt
```

**Chạy đánh giá:**

```powershell
python prototype-kion\evaluate.py
```

**Chạy demo có Neo4j:** Mở Neo4j Desktop và bật instance `kion-learning`.

Lệnh nhanh sau khi đã cài dependencies. Chính sách `RemoteSigned` chỉ áp dụng cho tiến trình PowerShell chạy demo.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\prototype-kion\run_demo.ps1
```

Script hỏi mật khẩu trên máy nếu phiên PowerShell chưa có `NEO4J_PASSWORD`, kiểm tra kết nối rồi mở giao diện. Dùng `-ImportSample` khi cần nạp mẫu và đã xác nhận đang kết nối đúng instance học `kion-learning`. Nếu muốn chạy từng bước để giải thích với thầy:

```powershell
$neo4jSecret = Read-Host 'Neo4j password' -AsSecureString
$env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new('', $neo4jSecret).Password
python prototype-kion\neo4j_demo.py check
python prototype-kion\neo4j_demo.py recommend 705
python -m streamlit run prototype-kion\app_neo4j.py
```

Nếu cổng hoặc tên DB khác cấu hình mặc định, đặt thêm `NEO4J_URI`, `NEO4J_USER`, `NEO4J_DATABASE` trong cùng phiên PowerShell. Mặc định: `bolt://127.0.0.1:7687`, `neo4j`, `neo4j`. Không gửi mật khẩu vào chat hoặc đưa vào slide.

**Chạy dự phòng trên Neo4j riêng:** Tạo một instance mới, rỗng trong Neo4j Desktop với cổng Bolt riêng. Ví dụ nếu chọn cổng `7688`, chạy hai lệnh này từ một cửa sổ PowerShell mới. Nhập mật khẩu của instance riêng khi được hỏi. Lần chạy sau có thể bỏ `-ImportSample`.

```powershell
$env:NEO4J_URI = 'bolt://127.0.0.1:7688'
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\prototype-kion\run_demo.ps1 -ImportSample
```

**Thử phản ứng với hành động mới:** Dùng một mã hồ sơ chưa có lịch sử. Ví dụ dưới đây dùng ba ID phim khác nhau trong mẫu Kion.

Trong Streamlit, hồ sơ mới có thể chọn tối đa ba thể loại rồi bấm **Xem gợi ý** để nhận tối đa 10 phim phù hợp theo độ phổ biến. Chọn **Bỏ qua** để dùng danh sách phổ biến chung. Neo4j lưu lựa chọn hoặc trạng thái bỏ qua cho lần tải lại. Từ thao tác mở phim hoặc Yêu thích đầu tiên, danh sách được tính theo lịch sử.

```powershell
python prototype-kion\neo4j_demo.py recommend 10000000
python prototype-kion\neo4j_demo.py watch 10000000 9728
python prototype-kion\neo4j_demo.py recommend 10000000
python prototype-kion\neo4j_demo.py favorite 10000000 13865
python prototype-kion\neo4j_demo.py recommend 10000000
python prototype-kion\neo4j_demo.py watch 10000000 3734
python prototype-kion\neo4j_demo.py recommend 10000000
```

Nếu danh sách khác ví dụ, chọn ba phim khác nhau từ kết quả thực tế. Lệnh `watch` và nút **Xem phim** ghi cạnh `OPENED`; thao tác **Yêu thích** ghi cạnh `FAVORITED`. Lượt xem gốc Kion nằm trên cạnh `WATCHED` và là nguồn duy nhất của độ phổ biến nền. Cả ba cạnh đều loại phim tương ứng khỏi mục khám phá. Các thao tác online được lưu trong Neo4j qua lần tải lại. Để bỏ Yêu thích phim `13865`, dùng `python prototype-kion\neo4j_demo.py unfavorite 10000000 13865`.

**Cách chọn phương pháp theo lịch sử demo**

- **0 phim** dùng độ phổ biến trong mẫu Kion.
- **1–2 phim khác nhau** dùng thể loại kết hợp log-popularity, với `alpha = 0.10`.
- **Từ 3 phim khác nhau** dùng `results/itemknn_neighbors.npz`. Ứng viên thiếu điểm hàng xóm được xếp theo độ phổ biến rồi theo ID. Khi chưa có artifact, demo dùng phương pháp thể loại.

Với hồ sơ chỉ có lượt xem Kion, ItemKNN cộng điểm tương đồng không trọng số. Thể loại cân lượt xem theo `0.2 + 0.8 × watched_pct/100`, với tỷ lệ thiếu được tính là 0. Trong cả hai phương pháp, mở phim có trọng số `0.15`, Yêu thích có trọng số `5.0` và mỗi phim đóng góp theo tín hiệu mạnh nhất. Khi bằng điểm, demo ưu tiên phim phổ biến hơn rồi ID nhỏ hơn.

**Giao diện xem trước không cần Neo4j:**

```powershell
python -m streamlit run prototype-kion\app.py
```

## Định nghĩa phép đánh giá

- Chia toàn cục theo `last_watch_dt`: train đến **04/08/2021**, validation **05–14/08/2021**, test từ **15/08/2021**. Chỉ phim xuất hiện trong train được làm ứng viên. Phim user đã xem trong train bị lọc khỏi gợi ý.
- Chọn ngẫu nhiên có seed 42 tối đa 3.000 user có ít nhất 3 tương tác train và ít nhất 1 lượt xem tương lai của phim trong catalog train cho mỗi tập validation/test. Hai tập user có thể trùng nhau vì phép chia theo **thời gian**, không phải chia theo user.
- Mỗi phương pháp xếp hạng cùng một kho **11.531 phim** đã xuất hiện trong train; không lấy mẫu phim âm lúc test. Metric là trung bình trên user của Recall@10 và NDCG@10.
- Một nhãn phụ “xem sâu” được định nghĩa thực nghiệm là `watched_pct >= 50`. Đây là proxy cho mức độ xem, **không phải bằng chứng người dùng thích phim**. Không có dữ liệu impression nên không đo được CTR.
- `last_watch_dt` chỉ giữ **ngày xem gần nhất của cặp user–phim**. Một cặp ở test có thể đã được xem trước mốc train nhưng không còn bản ghi lần xem đầu. Vì vậy phép thử hiện tại chỉ là **benchmark sơ bộ theo ngày xem gần nhất**, chưa chứng minh khả năng dự đoán chính xác lượt xem đầu tiên của phim mới đối với user.
- Điểm `genre_score` đi theo đường User–WATCHED→Movie–IN_GENRE→Genre←IN_GENRE–Movie. Lượt xem train đóng góp trọng số `0.2 + 0.8 × watched_pct/100`. Điểm cuối là `alpha × genre_score + (1-alpha) × log-popularity`, với `alpha` chọn trên validation; test chỉ dùng một lần để báo kết quả.
- Giao diện Neo4j xếp hạng trong kho **mẫu nhỏ** đang có trên graph, với lịch sử và độ phổ biến lấy từ graph. Số đo offline được tính trên dữ liệu Kion đầy đủ theo giao thức chia thời gian.

## Trạng thái kiểm chứng

Ngày 12/11/2026, lần chạy baseline trên gói Kion đầy đủ tạo `results/evaluation.json`. Bản xem trước `app.py` đã được thử với hồ sơ mới và user 705.

Ngày 25/11/2026, top 10 của 1.504 hồ sơ khớp từng vị trí với evaluator khi hai bên dùng cùng 2.118 phim mẫu, lịch sử Kion và số đếm phổ biến.

Cùng ngày, demo chạy qua Streamlit AppTest với artifact ItemKNN thật trên instance **`kion-learning`**, Neo4j Enterprise 2026.10.0 tại `bolt://127.0.0.1:7687`. Trước phép thử có 500 `User`, 2.118 `Movie`, 6.608 `WATCHED`, 0 `Genre` và 0 `IN_GENRE`. Hồ sơ 705 nhận đủ 10 phim. Với hồ sơ mới, phim đứng đầu ở các mốc 0, 1, 2 và 3 phim khác nhau lần lượt là `9728`, `13865`, `3734` và `12995`. Mốc 3 đổi thứ tự các phim còn lại. Phim đã tương tác rời danh sách, phiên mở lại giữ đúng top 10 và số `WATCHED` giữ ở 6.608.

Bản dự phòng cũng qua cùng phép thử trên instance Neo4j Community 2026.10.0 tạm. Mẫu được nạp vào cơ sở dữ liệu rỗng của phiên tạm, tạo thêm 66 `Genre` và 5.549 `IN_GENRE`. Top 10 ở cả bốn mốc trùng với kết quả trên `kion-learning`.

Nguồn dữ liệu: [KION_DATASET](https://github.com/irsafilo/KION_DATASET). Bài báo tham khảo cho câu hỏi về mức độ xem: [Beyond Immediate Click, RecSys 2025](https://doi.org/10.1145/3705328.3748076). Đây là một thí nghiệm riêng của đồ án, không tái tạo mô hình hay giao thức của bài báo.
