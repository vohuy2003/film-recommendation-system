# Bàn giao Graduation Research 2 cho Claude

**Ngày kiểm tra** 07/12/2026 · **Sinh viên** Võ Chiến Huy · **MSSV** 20215208

## Đọc trước

- **Đề tài HUST** “Hệ khuyến nghị thời gian thực ứng dụng Graph Databases”. Bài toán cụ thể là chọn và xếp hạng những phim người dùng có khả năng muốn xem dựa trên lịch sử tương tác. Người dùng ưu tiên một sản phẩm chạy được, có thí nghiệm kiểm chứng và có thể giải thích trước giảng viên.
- **Có ba phần đã làm thật.** Có demo Neo4j/Streamlit chạy luồng cá nhân hóa với ItemKNN, có benchmark offline trên Kion với năm mô hình và ItemKNN, và có web Jellyfin/ScreenHarbour duyệt 14 phim. Ba phần ở mức tích hợp khác nhau. **Mult‑VAE đã được chọn làm mô hình chính và đã huấn luyện offline. Demo Neo4j vẫn dùng ItemKNN. Chưa thấy web Jellyfin gọi bộ gợi ý, áp luồng chọn thể loại hoặc có hàng Top Picks cá nhân hóa.**
- **Điểm chuẩn hiện có** của Mult‑VAE trên test Kion là Recall@10 **12,87%** theo mẫu số cũ, NDCG@10 **0,09075**. Đã chốt mẫu số Recall mới và ghi nhận thêm Precision@K. Chấm thử từ top 10 đã lưu cho riêng Mult‑VAE cho **Recall mới 13,00%** và **Precision@10 2,95%**. Bảng so sánh chính thức vẫn là kết quả cũ, chưa chấm lại đồng loạt.
- **Bước tiếp theo đề xuất** là tái lập và cập nhật phép chấm trên các danh sách đã lưu. Sau đó đo Mult‑VAE với cấu hình huấn luyện rộng hơn nếu người dùng muốn nâng chất lượng, rồi ghép bộ gợi ý vào web theo thiết kế Home đã trao đổi. Có thể lần lượt hoàn thiện từng phần mà không cần video thật.
- **Workspace Windows** `D:\KING\IT\2026.1\Graduation Research 2`. Tệp này là ảnh chụp trạng thái mới. [`HANDOFF.md`](HANDOFF.md) là bàn giao lịch sử cho Antigravity, phần đầu mô tả giai đoạn trước khi có mô hình và web.

### Phạm vi xác minh

Nguồn gồm lịch sử hội thoại có trong ngữ cảnh, tài liệu và mã tại workspace, bản đề xuất Astra còn đọc được từ tệp văn bản đính kèm, kết quả chạy và README của các phần việc. Một số phản hồi và log từ các lượt cũ hoặc chat chuyên môn chỉ còn dấu vết trong hội thoại và tệp kết quả. Chưa xác minh đầy đủ nội dung của từng chat riêng, tiến độ GraphAcademy hiện tại, bài đã nộp lên form hay chấm điểm của giảng viên. Ngày 07/12 đã kiểm tra cú pháp và chạy lại test fixture TMDB. Kết quả GPU, Neo4j, Chromium và TMDB live được ghi theo các lần chạy trước. Lượt bàn giao này chỉ tạo tài liệu.

## 1. Mục tiêu và cách biết đã hoàn thành

**Câu hỏi nghiên cứu đang theo đuổi** là lịch sử xem giúp hệ gợi ý đưa phim phù hợp lên đầu danh sách tốt hơn phim phổ biến hoặc các phương pháp đơn giản đến đâu, trong điều kiện người dùng hiếm khi chấm sao. Kion còn cho phép thử thêm câu hỏi tỷ lệ xem có cải thiện gợi ý hay không. Ở cấp sản phẩm, người dùng muốn duyệt kho phim, xem chi tiết, nhận gợi ý cá nhân và thấy danh sách phản ứng khi hồ sơ có tín hiệu mới.

**Tiêu chí nghiệm thu làm việc**, suy ra từ những gì người dùng yêu cầu và các tài liệu dự án:

1. **Thí nghiệm có thể tái lập.** Cùng mốc thời gian, tập người dùng, phim ứng viên và cách chấm cho các phương pháp. Có baseline, kết quả theo nhóm lịch sử và bằng chứng mô hình tốt hơn ở đâu, sai ở đâu.
2. **Ứng dụng bán hoàn chỉnh trình diễn được.** Có hồ sơ mới và hồ sơ đã có lịch sử, danh mục và thông tin phim, lựa chọn thể loại hoặc bỏ qua, gợi ý phản ứng với tín hiệu mới, và truy ra ID phim đúng từ gợi ý tới chi tiết. Người dùng chấp nhận phạm vi hiện thời là danh mục chỉ duyệt vì chưa có kho video.
3. **Báo cáo dựa trên sản phẩm.** Mô tả đúng cái đã làm và đã đo. Minh chứng nằm trong PDF, số liệu có giải thích và nguồn, demo đủ minh họa một hành trình người dùng. Trình bày rõ ứng dụng đang chạy phương pháp nào và phương pháp nào mới có kết quả offline.

Mốc người dùng muốn là tới **giữa bước 5** của kế hoạch ban đầu, có ứng dụng bán hoàn chỉnh, và kỳ vọng khoảng **70–80%** kết quả môn. Đây là mục tiêu về mức sản phẩm, chưa có rubric để xác nhận phần trăm đã đạt. Mốc tối thiểu 40% được nhắc trong một lần chuẩn bị báo cáo trước đó. Ảnh thông báo nộp điểm quá trình ghi tối đa 5 trang và hạn 23:59 ngày 25/11/2026. Về sau người dùng yêu cầu bản soạn LaTeX được viết thoải mái về độ dài. Yêu cầu đó mô tả bản soạn. Tình trạng nộp và giới hạn thực tế cho bản nộp chưa được xác minh lại.

## 2. Quyết định hiện hành và diễn tiến

| Giai đoạn | Điều đã xảy ra | Cách dùng thông tin này |
| --- | --- | --- |
| Học Neo4j và chọn dữ liệu | Học GraphAcademy theo phần Read, thực hành node, relationship và import. Có sẵn MovieLens‑1M, sau đó lấy thêm dữ liệu Kion và dựng graph mẫu. Người dùng đã hỏi so sánh `MATCH` với MySQL. | Neo4j Desktop là nơi đã import graph Kion. Aura Console là quản lý dịch vụ cloud. GraphAcademy là trang học. Dùng đúng môi trường khi hướng dẫn. |
| Ba ý của thầy | Các ý còn thấy trong lịch sử là **bổ sung dataset**, **tìm phương pháp gợi ý phim mới** và **tìm cách đánh giá**. Kion đã được bổ sung, các bài gần đây đã được khảo sát, phép chia thời gian và benchmark đã chạy. | Đây là tóm tắt theo lời người dùng và tài liệu, chưa có nguyên văn đủ ba nhận xét của giảng viên. |
| Prototype và kế hoạch Astra | Làm baseline phổ biến và thể loại, thêm ItemKNN, thử LightGCN, phân tích hiệu quả, đưa chính sách theo độ dài lịch sử vào demo Neo4j. Bản đề xuất Astra ban đầu đặt LightGCN ở giai đoạn cá nhân hóa và muốn kiểm tra xem tỷ lệ xem có ích không. | Kết quả Kion dẫn tới ItemKNN trong demo và Mult‑VAE là lựa chọn mô hình chính về sau. Các đoạn roadmap cũ ưu tiên LightGCN mô tả quyết định tại thời điểm đó. |
| Nghiên cứu mô hình | Đã triển khai, huấn luyện hoặc fit, tinh chỉnh và chấm **LightGCN, LightGCL, BPR‑MF, EASE, Mult‑VAE**. Người dùng chốt **Mult‑VAE** làm gợi ý chính, vẫn muốn hiểu cả năm mô hình cho các bài toán khác. | Hai phương pháp cơ bản là phổ biến và thể loại. ItemKNN là đối chứng lọc cộng tác. Cộng năm ứng viên thành tám phương pháp nếu đếm theo luồng học của người dùng. |
| Web phim | Chọn dùng mã nguồn có sẵn. Jellyfin làm backend danh mục, tài khoản và API. ScreenHarbour cung cấp giao diện, được đóng gói thành plugin máy chủ. Yêu cầu hiện tại là chạy local, giao diện tiếng Anh, bỏ hàng Streaming services, có ảnh và thông tin, bấm vào chỉ xem chi tiết. | Trì hoãn kho video, phát thật, hiệu ứng chuyển cảnh nâng cao và quyết định lưu trữ S3/Drive. Giao diện hoạt động qua Jellyfin Web, không cần extension cho demo chính. |
| Home theo ý người dùng | Hàng gợi ý tổng là **10 phim điểm cao nhất**, bên dưới khoảng **5 hàng thể loại**, mỗi hàng tối đa 10 phim. Cuộc trao đổi gần nhất về Home xét phương án dùng điểm Mult‑VAE rồi **lọc theo thể loại** để xếp các hàng dưới. Hồ sơ mới chọn tối đa 3 thể loại hoặc bỏ qua để dùng phổ biến. | Onboarding đã có trong demo Neo4j. Các hàng Home cá nhân hóa là thiết kế cho web, cần xác nhận cách chọn 5 thể loại, cách xử lý trùng phim và phim thiếu metadata khi triển khai. Cần xếp hoặc lọc trên danh sách ứng viên đủ rộng cho từng thể loại, vì top 10 toàn cục thường không đủ để tạo 5 hàng. |
| Cập nhật phép chấm | Chốt Recall@K theo Mult‑VAE, mẫu số `min(K, số phim hợp lệ trong test)`. Sau đó ghi thêm đề xuất Precision@K. | Lưu yêu cầu trong [`GHI_CHU_RECALL_AT_K.md`](prototype-kion/GHI_CHU_RECALL_AT_K.md). Giữ phép tính cũ để đối chiếu lịch sử, gắn phiên bản giao thức cho lần chấm mới. |

## 3. Dữ liệu và vai trò của Neo4j

| Dữ liệu | Dùng ở đâu | Tệp và lưu ý |
| --- | --- | --- |
| **MTS Kion công khai** | Dữ liệu chính của benchmark. Dùng `content_type == film` và `item_id` gốc. | [`data/kion-learning/`](data/kion-learning/) có `data_en.zip`, `items_en.csv`, hướng dẫn và mã tạo mẫu. Tệp ZIP khoảng 77 MB, có dữ liệu tương tác, phim và người dùng. Các trường quan trọng là `user_id`, `item_id`, `last_watch_dt`, `total_dur`, `watched_pct`, metadata tựa, năm, thể loại, diễn viên và đạo diễn. [Nguồn phát hành](https://github.com/irsafilo/KION_DATASET) |
| **Kion mẫu học Neo4j** | Demo tương tác và xem graph, gồm **500 User, 2.118 Movie, 6.608 WATCHED**. | `sample_films.csv`, `sample_interactions.csv`, `sample_manifest.json`, `prepare_sample.py`. Seed 42, chọn người có ít nhất 5 tương tác phim tính trên lịch sử mẫu. Dùng Kion đầy đủ với phép chia mốc thời gian cho benchmark. |
| **MovieLens‑1M** | Đã có trên máy, phù hợp cho phép thử riêng với dữ liệu chấm sao. | [`data/ml-1m/`](data/ml-1m/) có `ratings.dat`, `movies.dat`, `users.dat`, README, ngoài ra có bản ZIP và checksum. Chưa xác minh kết quả huấn luyện Mult‑VAE trên MovieLens của đồ án. |
| **MovieLens‑20M** | Bộ dùng trong bảng kết quả 39,5% Recall@20 của bài Mult‑VAE. | Chưa thấy bản 20M trong thư mục `data`. Để tái lập cần bộ 20M, cách biến rating từ 4 sao thành tương tác dương, cách chia người dùng và giữ 80% ngẫu nhiên trong hồ sơ test làm đầu vào, cùng định nghĩa Recall@20. [Bài gốc, mục 4](https://arxiv.org/html/1802.05814#S4) |

Kion ghi **ngày xem gần nhất của mỗi cặp người–phim**. Phép thử dự đoán phim có bản ghi ở giai đoạn sau. Nó không xác định chắc một lần xem đầu tiên hay việc người dùng từng được hiển thị gợi ý. `watched_pct >= 50` là tín hiệu xem sâu trong thí nghiệm, chưa phải nhãn người dùng thích phim. Muốn đo CTR cần log hiển thị và nhấp của app.

**Neo4j** là graph database NoSQL cho lịch sử và quan hệ. **Cypher** đọc hay ghi các mẫu kết nối. Mô hình chính của graph là `(User)-[:WATCHED]->(Movie)` với khóa `user_id`, `item_id`. `WATCHED` chứa lượt xem gốc. Demo ghi `OPENED` khi mở giả lập và `FAVORITED` khi bấm yêu thích. `Movie` có thể nối `Genre` bằng `IN_GENRE` trong bản import qua script. Instance Desktop `kion-learning` ở lần thử 25/11 chưa có các node `Genre` riêng, demo vẫn dùng thuộc tính thể loại trên phim. Instance dự phòng nhập bằng script có 66 `Genre` và 5.549 `IN_GENRE`.

## 4. Benchmark, mô hình và kết quả

### Cách kiểm tra

- Chia toàn cục theo `last_watch_dt`: train **13/03–04/08/2021**, validation **05–14/08**, test **15–22/08**. Train có **645.560 người, 11.531 phim và 3.341.444 tương tác phim**, trung bình khoảng 5,2 phim mỗi người.
- Benchmark năm mô hình và ItemKNN dùng cohort `3+` gồm **3.000 người test**, seed 42, mỗi người có ít nhất 3 tương tác train và ít nhất 1 phim test nằm trong kho train. Nhãn xem ít nhất 50% có **1.764 người test đủ điều kiện**. Các nhóm 3–5, 6–10, 11+ dựa trên số tương tác train. `evaluation_policy.json` là phép thử riêng có thêm nhóm 0 và 1–2 phim.
- Xếp hạng kho phim train, loại phim người đó đã xem trong train, dùng độ phổ biến train rồi `item_id` làm quy tắc khi bằng điểm. Tất cả các mô hình chấm cùng danh sách ứng viên theo người. Lấy mẫu phim âm lúc huấn luyện một số mô hình là bước khác với chấm toàn kho lúc test. Chọn cấu hình theo **NDCG@10 lượt xem trên validation**.
- `Recall@K` cũ là `hits / |R_u|`, mới là `hits / min(K, |R_u|)`. `R_u` là các phim đáp án hợp lệ của người dùng. `Precision@K = hits / K`. `NDCG@K` thưởng nhiều hơn khi phim đúng nằm gần đầu và chuẩn hóa theo danh sách lý tưởng. Tính riêng từng người rồi lấy trung bình trong nhóm hợp lệ của từng nhãn.
- Ví dụ với K=10, trúng 2 trong 3 phim đáp án cho Recall mới **66,7%** và Precision **20%**. Trúng 10 khi có 69 phim đáp án cho Recall mới **100%**. Các con số này là kết quả đối chiếu danh sách với lịch sử, chưa phải tỷ lệ nhấp trên app.

### Bảng test chính đã lưu

Nguồn [`prototype-kion/results/model_benchmark.json`](prototype-kion/results/model_benchmark.json). **Tất cả cột Recall trong bảng dùng công thức cũ.**

| Phương pháp | Recall@10 lượt xem | NDCG@10 lượt xem | Recall@10 xem ≥50% | NDCG@10 xem ≥50% |
| --- | ---: | ---: | ---: | ---: |
| **Mult‑VAE** | **12,87%** | **0,09075** | **15,03%** | **0,10258** |
| EASE | 12,08% | 0,08654 | 14,33% | 0,09928 |
| ItemKNN | 11,84% | 0,08673 | 14,10% | 0,10021 |
| LightGCN | 11,02% | 0,08321 | 12,81% | 0,09507 |
| BPR‑MF | 10,07% | 0,07686 | 11,81% | 0,08717 |
| LightGCL | 9,88% | 0,07118 | 11,49% | 0,07875 |

Ở thí nghiệm baseline ban đầu, gợi ý phổ biến đạt Recall@10 **9,32%**, thể loại kết hợp phổ biến **10,04%**. Dữ liệu và phép chấm đầy đủ ở [`evaluation.json`](prototype-kion/results/evaluation.json). Khi đưa vào một bảng mới, kiểm tra cohort và quy tắc của phép đo thay vì ghép số theo tên phương pháp.

**Mult‑VAE** dẫn trên bảng chính, mức hơn ItemKNN nhỏ. NDCG test qua seed 42/43/44 là 0,09075 / 0,09202 / 0,09087. Chênh lệch NDCG so với ItemKNN cho seed 42 là +0,00401, khoảng tin cậy 95% có chứa 0. Phép tổng hợp ba seed trong JSON ghi +0,00448, CI khoảng [0,00040; 0,00865]. Đây là bằng chứng theo giao thức hiện tại. Cấu hình chính dùng hidden 200, latent 64, batch 512, learning rate 0,001, beta cap 0,2, thử hai mức dropout 0,5 và 0,2, chọn 0,5 và epoch 8 trên validation. Kết quả cho thấy còn dư địa kiểm tra cấu hình. Nguyên nhân chênh lệch giữa Kion và bài gốc chưa được tách riêng bằng đối chứng về lượng dữ liệu, giao thức và ngân sách huấn luyện. [Cấu hình](prototype-kion/results/mult_vae/kion/selection.json)

**Chấm nhanh riêng Mult‑VAE trên 3.000 danh sách test đã lưu:** tổng **886 phim trúng trên 30.000 vị trí**, trung bình **0,295 phim trúng/danh sách**, **Precision@10 2,95%**, **24,63% người** có ít nhất một phim trúng. Recall đổi từ **12,87% lên 13,00%** vì chỉ **116 người** có trên 10 phim đáp án hợp lệ. Phép đo kiểm tra nhanh chủ yếu xác định tác động của công thức, chưa ghi vào JSON benchmark. [Các danh sách test](prototype-kion/results/mult_vae/kion/test_top10.npz)

### Điều đã học từ thử nghiệm

- **LightGCN** đã đối chiếu phép lan truyền, gradient và sampler trên graph nhỏ, chưa thấy lỗi trong các phần đã audit. Dò thêm cấu hình và biến thể cân loss theo tỷ lệ xem. Với cặp đối chứng 32 chiều, NDCG@10 test giảm từ **0,08390** xuống **0,08293** khi thêm trọng số xem, khoảng tin cậy chênh lệch chứa 0. Kết quả này thuộc cặp đối chứng riêng, khác run ở bảng chính. Các giả thuyết về độ thưa, độ phổ biến và cách lấy mẫu vẫn cần phép kiểm tra tách riêng. [Chẩn đoán LightGCN](prototype-kion/results/lightgcn_diagnosis/README.md)
- **EASE** học trọng số giữa các phim từ ma trận tương tác và fit bằng phép giải tuyến tính. EASE mạnh hơn LightGCN và LightGCL trong benchmark Kion hiện tại. **BPR‑MF** học embedding bằng cách xếp phim đã có tương tác cao hơn phim âm được lấy mẫu. **LightGCL** là mô hình đồ thị có học tương phản và nhánh nhìn cấu trúc toàn cục bằng SVD. Kiểm tra `preparation.json` và `selection.json` để biết chế độ, checkpoint và ngân sách của chính run đã chấm. Các mục ghi “đang chờ” trong README kỹ thuật cũ có thể đã được thay bởi artifacts thật trong `results/`.
- Mã trong dự án triển khai các phương pháp đã công bố bằng PyTorch hoặc NumPy/SciPy, cộng phần chuẩn bị Kion, huấn luyện, xếp hạng và chấm điểm. Phần đóng góp của đồ án là cách triển khai, kiểm tra trên Kion và nối vào sản phẩm theo phạm vi đã xác nhận.
- Để so với **39,5% Recall@20** của bài Mult‑VAE cần tái lập cùng MovieLens‑20M, lọc người/phim theo bài, dùng cùng cách chia và mẫu số. Kion 12,87% là top 10 theo thời gian. Điểm từ báo cáo Prime Video cũng có thiết kế khác, mỗi câu hỏi có 1 ứng viên đúng và 20 ứng viên lấy mẫu. Dùng kết quả cùng giao thức để kết luận mô hình nào hơn.

## 5. Hai bản demo và luồng TMDB

### 5.1. Neo4j và Streamlit

`prototype-kion/app_neo4j.py` dùng Python Driver gọi `neo4j_demo.py`. `app.py` là bản xem trước từ CSV và lưu tương tác trong phiên. Demo Neo4j lưu bền vững onboarding và hành động. Luồng đã xây như sau:

1. **Hồ sơ chưa có lịch sử** chọn tối đa ba thể loại. Xếp các phim trong thể loại đã chọn theo độ phổ biến. Bỏ qua thì dùng phổ biến chung.
2. **Có 1–2 phim khác nhau** thì gợi ý theo thể loại và log-popularity, `alpha = 0.10`.
3. **Từ 3 phim khác nhau** thì dùng bảng hàng xóm ItemKNN đã tính trước. Cộng tín hiệu từ nhiều phim, lọc phim đã tương tác và dùng độ phổ biến để lấp các vị trí thiếu. Khi thiếu artifact hàng xóm, demo quay về xếp theo thể loại.
4. `WATCHED`, `OPENED`, `FAVORITED` đều có thể tạo lịch sử và loại phim khỏi mục khám phá. Nguồn độ phổ biến nền chỉ là `WATCHED` của Kion. Trọng số mô phỏng mở phim 0,15 và yêu thích 5,0 là quy tắc sản phẩm của prototype. Chưa có dữ liệu yêu thích Kion để học hay xác nhận hai trọng số đó.

**Kiểm chứng lịch sử ngày 25/11:** Neo4j thật, AppTest và ItemKNN artifact đã qua kịch bản hồ sơ 705 và hồ sơ mới. Phim đứng đầu ở mốc 0/1/2/3 phim lần lượt là `9728`, `13865`, `3734`, `12995`. Phiên mở lại giữ top 10 và số cạnh `WATCHED` vẫn là 6.608. Top 10 của 1.504 hồ sơ khớp evaluator khi dùng chung kho mẫu, lịch sử và số đếm phổ biến. Instance Community dự phòng cũng chạy được. [README demo](prototype-kion/README.md#trạng-thái-kiểm-chứng)

**Sự cố học được:** Import từng lỗi tạo `NODE KEY` vì node `Movie` cũ thiếu `item_id`. Sau khi người dùng xử lý bản nháp cũ, ảnh kết quả xác nhận nạp thành công. Nếu lỗi lặp lại, kiểm tra chính xác node và instance bằng truy vấn chỉ đọc trước khi cân nhắc xử lý dữ liệu. Neo4j Desktop từng báo cổng Bolt 7687 đang bị chiếm, cần xác định tiến trình sở hữu rồi chọn cổng riêng hoặc xử lý đúng tiến trình. PowerShell từng chặn `run_demo.ps1`; README dùng `-NoProfile -ExecutionPolicy RemoteSigned` cho riêng tiến trình chạy script. Gọi Python và Streamlit trực tiếp cũng được.

### 5.2. Web Jellyfin và ScreenHarbour

- `movie-app/jellyfin/` chạy Jellyfin **10.11.11** Windows Portable, loopback **18096**. `movie-app/screenharbour/` build plugin GR2 và dùng File Transformation **3.0.1.0** để nạp giao diện. Máy thử riêng **18097** có database, config, log và plugin riêng. Bốn kho mã upstream chỉnh sửa được tại local. Bản demo đang dùng binary phát hành chính thức và plugin đã build. Build từ source Jellyfin là một luồng riêng.
- `catalog_seed.json` và `export_catalog.py` sinh `movies.json` gồm **14 phim**. Hợp đồng đang có `item_id`, `title`, `original_title`, `year`, `genres`, `overview`, `playable`, `poster`, `backdrop`. Mỗi phim được nhập vào `GR2 Catalog` dưới ID ổn định, với đường dẫn `kion-<item_id>` và tag `GR2_CATALOG_ONLY`. `runtime/catalog-map.json` ánh xạ mã Kion sang ID Jellyfin, sinh lại bằng import.
- Giao diện đã chuyển **tiếng Anh**, bỏ **Streaming services**, giữ **My Media** và phim mới thêm. Thẻ phim mở chi tiết và hiển thị **No video available** khi chưa có kho video. `catalog-policy.ts`, `catalog.css` và `prepare.mjs` giữ thay đổi riêng của GR2. Server plugin đã thay cách cài Chrome extension cho luồng chính. Bản extension còn để thử đối chiếu. Quick Connect là luồng cấp quyền từ một Jellyfin đã đăng nhập, còn trình diễn dùng tài khoản chỉ duyệt được tạo cục bộ.
- **Kiểm chứng lịch sử 28/11:** 14 phim qua API và Chromium trên 18096 và 18097, tìm theo tiêu đề, kiểm ID, mô tả và thể loại. The Kid có poster từ manifest, Up dùng ảnh mặc định. Cả hai mở đúng chi tiết và UI không gọi phát. API lần đó có **3 poster từ manifest, 11 ảnh mặc định**, map giữ nguyên checksum khi import lại. NFO cộng poster đơn thuần chỉ quét được 0 phim, nên dùng placeholder `.disc` rỗng. Đường dẫn phát thô từng trả HTTP 500 do FFmpeg đọc tệp rỗng, vì thế cần chặn gọi phát ngay trên giao diện và kiểm quyền sao cho đúng phạm vi chỉ duyệt. [Hướng dẫn Jellyfin](movie-app/jellyfin/README.md) · [Kiểm chứng ScreenHarbour](movie-app/screenharbour/README.md)
- **Phần đang thiếu:** chưa thấy kết nối từ Jellyfin user tới hồ sơ khuyến nghị, API điểm Mult‑VAE hoặc Home cá nhân hóa. Cần map Kion `item_id` với Jellyfin item ID ổn định. Chỉ 14 phim có mặt trên web nên phải quyết định kho đủ rộng cho gợi ý demo, hoặc nói rõ khi giới hạn danh mục. Quyết định cơ sở dữ liệu ứng dụng riêng, kho video, hiệu ứng và phát video đang để mở.

### 5.3. Bot TMDB

- Bot dùng **một nguồn TMDB** cho poster, backdrop, logo và bổ sung metadata như thời lượng hay điểm TMDB. Đây là phần dữ liệu hiển thị, tách với việc huấn luyện mô hình. Đầu vào là `items_en.csv` và mẫu 20 ID, gồm 14 phim web cộng 6 phim bổ sung.
- **Kion ID dùng làm khóa nội bộ.** `verified_links.json` là bản đồ đã đối chiếu **Kion ID → TMDB ID**. Tra thẳng bằng TMDB ID cho cặp đã duyệt. Với phim mới chưa có map, tìm theo tựa gốc, sau đó đến tên tiếng Anh và đối chiếu năm/đạo diễn để tránh nhầm phim trùng tên hoặc bản làm lại. Dùng danh sách `needs_review` cho kết quả chưa chắc. Các trường hợp Little Women, Mulan và tên Kion *Get the Knives* của *Knives Out* đã được dùng để thử.
- Chọn ảnh rõ, poster dọc rộng ít nhất 780 px, backdrop ngang rộng ít nhất 1920 px, logo PNG trong suốt. Lưu URL, kích thước, SHA-256 và cache cục bộ để import và dùng lại. Giới hạn 20 là mẫu kiểm tra có chủ đích, chưa có kết quả chạy cho toàn kho.
- **Live 29/11:** ghép đủ **20/20**, đã kiểm đủ **60 ảnh** và trường số liệu theo báo cáo. Fixture cố ý chỉ ghép 17 và có ca ảnh thiếu hoặc lỗi. `results/live/` và `results/fixture/` là hai bộ đầu ra riêng. Ảnh live là bản xem trước. `movies.json` và báo cáo Jellyfin vẫn mô tả danh mục 14 phim với ảnh cũ. Chưa xác nhận ảnh live đã được nhập lên web. [README bot](movie-app/catalog/tmdb/README.md) · [Báo cáo live](movie-app/catalog/tmdb/results/live/summary.md)

## 6. Tài liệu nghiên cứu và bản báo cáo

### Nguồn gốc phương pháp và bộ dữ liệu

| Nguồn | Vai trò |
| --- | --- |
| [Liang và cộng sự, WWW 2018, Mult‑VAE](https://arxiv.org/abs/1802.05814) | Kiến trúc mô hình chính, huấn luyện trên dữ liệu phản hồi ngầm và công thức Recall có mẫu số giới hạn. [Notebook tác giả](https://github.com/dawenl/vae_cf) |
| [Sarwar và cộng sự, WWW 2001, Item-Based Collaborative Filtering](https://doi.org/10.1145/371920.372071) | Nền tảng phương pháp item–item. Bài gốc báo MAE dự đoán điểm sao, khác Recall Kion. |
| [Steck, WWW 2019, EASE](https://arxiv.org/abs/1905.03375) | Đối chứng tuyến tính mạnh. Bài áp dụng giao thức của Mult‑VAE và có kết quả MovieLens‑20M, Netflix Prize, Million Song. |
| [Rendle và cộng sự, UAI 2009, BPR](https://arxiv.org/abs/1205.2618) | Hàm mục tiêu xếp hạng từ phản hồi ngầm và nền tảng BPR‑MF. |
| [He và cộng sự, SIGIR 2020, LightGCN](https://arxiv.org/abs/2002.02126) · [Cai và cộng sự, ICLR 2023, LightGCL](https://arxiv.org/abs/2302.08191) | Nguồn hai mô hình đồ thị đã chạy. Cần gọi đúng tên LightGCN và LightGCL. |
| [Petrov và cộng sự, Kion 2022](https://arxiv.org/abs/2209.00325) | Nguồn bộ dữ liệu và bài thi Kion. Đội đầu đạt MAP@10 0,1221 trên tập test riêng, baseline phổ biến 0,0910. Bài thi có thêm người mới và dùng cách chấm riêng. |
| [Järvelin & Kekäläinen, 2002](https://doi.org/10.1145/582415.582418) · [Wang và cộng sự, 2013](https://proceedings.mlr.press/v30/Wang13.html) | Nguồn cho DCG, NDCG và cách giảm điểm theo thứ hạng. |
| [Time to Split, RecSys 2025](https://arxiv.org/abs/2507.16289) · [Widespread Flaws, RecSys 2023](https://arxiv.org/abs/2307.14951) | Nguồn tham khảo về chia thời gian và ảnh hưởng của cách lấy mẫu ứng viên. |

### Các bài mới và những gì thực sự dùng Kion

- **Beyond Immediate Click**, Jiang và cộng sự, RecSys 2025. Đã đọc phần đánh giá và lưu vào [`khao-sat-phuong-phap-va-danh-gia.md`](khao-sat-phuong-phap-va-danh-gia.md). Bài dùng dữ liệu Prime Video riêng, gợi ý theo thứ tự và mức độ xem. Họ báo Recall@5 95,89% trong một thiết lập xếp 21 ứng viên. Đồ án chưa triển khai mô hình của họ. [Bài báo](https://doi.org/10.1145/3705328.3748076)
- **eSASRec**, RecSys 2025. Dùng Kion, cửa sổ test 14 ngày, so mô hình theo thứ tự xem bằng NDCG@10 và Coverage@10. Một thay đổi kiến trúc cải thiện NDCG@10 tương đối khoảng 9% trên phép thử của họ. [Thiết lập và kết quả](https://arxiv.org/html/2508.06450#S4)
- **PNFRec**, RecSys 2025. Dùng cả tỷ lệ xem và thứ tự, đặt ngưỡng 15% cho phản hồi âm trong thí nghiệm Kion. Hướng này có ích nếu muốn kiểm tra xem tín hiệu bỏ xem sớm mang lại điều gì. [Thiết lập thí nghiệm](https://arxiv.org/html/2508.14786#S4)
- **Pre-trained LLMs Meet Sequential Recommenders**, ECIR 2026. Có thí nghiệm Kion chia theo thời gian, lọc người và phim theo ngưỡng 5 tương tác. Bảng 2 báo Recall@10 của SASRec **11,35%** và BERT4Rec **11,01%**. Đây là điểm trên tập người và phim đã lọc theo bài của họ. Tạo phép thử chung trước khi xếp hạng cùng Mult‑VAE của đồ án. [Bảng 1 và 2](https://arxiv.org/html/2604.21536#S4)
- **RecTools** có notebook hướng dẫn chạy EASE, BPR và ItemKNN thật trên Kion. Mốc gần nhất này minh họa cách nạp và dùng model. Trong số các nguồn đã kiểm tra, chưa xác minh được bài công bố có bảng điểm riêng cho Mult‑VAE, LightGCN và LightGCL trên đúng giao thức Kion của đồ án. SASRec còn là hướng nghiên cứu được đề xuất trong báo cáo. [Notebook RecTools](https://rectools.readthedocs.io/en/latest/examples/tutorials/baselines_extended_tutorial.html)

### Báo cáo và slide hiện có

- [`prototype-kion/BAO_CAO_TIEN_DO.md`](prototype-kion/BAO_CAO_TIEN_DO.md), [nguồn LaTeX cùng thư mục ảnh](prototype-kion/outputs/bao-cao-qua-trinh-graduation-research-2/), [PDF ngày 25/11](prototype-kion/outputs/bao-cao-qua-trinh-graduation-research-2.pdf). Có bảy phần: giới thiệu, kỹ thuật, dữ liệu, quy trình từ hồ sơ mới, đánh giá, demo minh họa, dự định. PDF mô tả giai đoạn Neo4j/ItemKNN. Danh mục LaTeX chưa phản ánh đầy đủ Mult‑VAE, BPR‑MF, LightGCL, hai metric mới và web. Đọc nguồn gốc trước khi chỉnh để giữ đúng phiên bản. Build TeX bằng XeLaTeX, font Times New Roman và Consolas. Giữ thư mục `images/` cạnh `main.tex`.
- Slide sửa gần nhất theo thời điểm tệp là [`GR2-goi-y-phim-bo-du-lieu-slide-2.pptx`](prototype-kion/outputs/GR2-goi-y-phim-bo-du-lieu-slide-2.pptx), ngày 30/11. Có thêm nhiều biến thể trong `prototype-kion/outputs/` và deck đề xuất cũ trong [`roadmap-giai-doan-1/presentation/`](roadmap-giai-doan-1/presentation/). Chưa xác minh deck nào đã trình bày.
- [`do-an-tot-nghiep-tu-van.tex`](do-an-tot-nghiep-tu-van.tex) và PDF cùng tên là tài liệu tư vấn ban đầu. Lộ trình đi từ nền tảng, khảo sát, thiết kế, nền tảng kỹ thuật, recommendation engine, real-time, đánh giá đến bảo vệ. [`roadmap-giai-doan-1/main.tex`](roadmap-giai-doan-1/main.tex) là bản kế hoạch chi tiết lúc ưu tiên MovieLens‑1M. Đọc như hồ sơ lịch sử. Các ý FastAPI, Kafka/Redis, dữ liệu video cloud và công thức temporal decay cũ chưa phải thiết kế đã triển khai. Bản đề xuất Astra có tóm tắt ở mục 2, bản gốc còn trong tệp đính kèm `Pasted text.txt` của chat cũ.

## 7. Cách mở và xác minh dự án

### Vị trí mã và Git

Tất cả đường dẫn tương đối trong tài liệu tính từ thư mục gốc workspace. Thư mục gốc, `prototype-kion` và phần tích hợp `movie-app` nằm ngoài Git. Không có nhánh hoặc commit tổng thể để khôi phục mã tự viết. Kiểm tra `git status --short --branch` ngày 07/12 cho thấy bốn kho upstream sạch, HEAD tách nhánh ở các commit sau:

| Kho | Thư mục local tương đối | Commit |
| --- | --- | --- |
| Jellyfin Server | `movie-app/jellyfin/source/jellyfin-10.11.11` | `1fbd8739292cce610231be93daf43368733edf63` |
| Jellyfin Web | `movie-app/jellyfin/source/jellyfin-web-10.11.11` | `35c0793ece3adbd247eab290ae1effab851f3d37` |
| File Transformation | `movie-app/jellyfin/source/file-transformation-3.0.1.0` | `2dd4279bc7aedd082de0639278f9142ead229a52` |
| ScreenHarbour | `movie-app/screenharbour/source/screenharbour` | `e3331e371f3a280a73069d9dda7c906670cfa934` |

Nên giữ mã tích hợp và manifest trước khi dựng lại upstream. Các thư mục `runtime/`, `.work/`, bản cài, cache, bản sao database và hồ sơ trình duyệt là đầu ra có thể tạo lại. Lịch sử Git của bốn kho chỉ cần khi muốn chỉnh upstream hoặc build lại từ source.

### Mã cần đọc trước

| Việc | Tệp quan trọng |
| --- | --- |
| Dữ liệu, tiêu chí đủ điều kiện và xếp hạng chung | `prototype-kion/lightgcn_data.py`, `ranking_core.py`, `evaluate.py`, `evaluate_policy.py` |
| Mô hình và cấu hình | `itemknn.py`, `lightgcn.py`, `lightgcn_benchmark.py`, `lightgcn_diagnosis.py`, `ease.py`, `bpr_mf.py`, `lightgcl.py`, `mult_vae.py` trong `prototype-kion/` |
| Bảng so sánh chung | `prototype-kion/benchmark_models.py`, `results/model_benchmark.json`, `evaluation.json`, `evaluation_comparison.json`, `evaluation_policy.json`, `itemknn_neighbors.npz` |
| Demo và truy vấn | `prototype-kion/app_neo4j.py`, `neo4j_demo.py`, `neo4j.cypher`, `app.py`, `run_demo.ps1` |
| Danh mục và web | `movie-app/catalog/catalog_seed.json`, `movies.json`, `export_catalog.py`, `artwork/`, `movie-app/jellyfin/catalog.py`, `start.ps1`, `movie-app/screenharbour/prepare.mjs`, `server-plugin.py`, `catalog-policy.ts`, `catalog.css` |
| TMDB | `movie-app/catalog/tmdb/collect.py`, `tmdb_client.py`, `artwork.py`, `verified_links.json`, `sample_20.json`, `test_preview.py`, `results/live/preview.json`, `results/live/summary.md` và `images/` |

### Windows, từ thư mục gốc

Môi trường kiểm tra lúc bàn giao thấy Python 3.13.12, Node v22.16.0 và XeLaTeX trên `PATH`. Đã thấy các module Python `numpy`, `pandas`, `scipy`, `torch`, `neo4j`, `streamlit`, `psutil`, `threadpoolctl` và `PIL`. `prototype-kion/requirements.txt` ấn định phụ thuộc demo, khi tái huấn luyện cần thêm PyTorch và các thư viện của từng script. Run Mult‑VAE chính ghi CUDA 12.8, PyTorch 2.11.0+cu128, GPU laptop RTX 3050 Ti. Đọc `run.json` để tái tạo môi trường nghiên cứu. Build plugin dùng Node/npm và **.NET SDK 9** theo README, có thể chỉ path qua `GR2_DOTNET`. Chưa xác minh SDK đang sẵn trên `PATH` ngày bàn giao.

**Demo Neo4j:** mở Neo4j Desktop và bật `kion-learning`, sau đó chạy:

```powershell
python -m pip install -r prototype-kion/requirements.txt
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\prototype-kion\run_demo.ps1
```

Script kiểm kết nối và hỏi mật khẩu ẩn. `-ImportSample` dùng khi cần nạp graph học đã chọn. Có thể thử bản không cần graph bằng `python -m streamlit run prototype-kion/app.py`. `neo4j_demo.py check` là bước chỉ đọc khi cần đối chiếu số nút và cạnh. Xem [`prototype-kion/README.md`](prototype-kion/README.md) cho các lệnh `recommend`, `watch`, `favorite` và fallback cổng 7688.

**Benchmark:** chạy `python -B prototype-kion/benchmark_models.py --help` để xem tham số. Lệnh đầy đủ `python -B prototype-kion/benchmark_models.py` dùng artifacts đã lưu và **ghi lại** `results/model_benchmark.json`. Nếu so công thức mới, lưu bảng cũ trước và xuất một tệp phiên bản mới. Mã hiện tái tạo ItemKNN từ `results/itemknn_neighbors.npz` và LightGCN tham chiếu từ `results/lightgcn_diagnosis/embeddings_d32.npz`. Sau đó đọc top 10 của các ứng viên theo các thư mục `MODEL_FOLDERS`, kiểm mảng ID người dùng và các luật loại phim. Nếu thấy lỗi thiếu artifact, mở mã và xác định đúng run, tránh nhầm thư mục `smoke_*` với kết quả Kion. Với Mult‑VAE, `tune` và `test` dùng `--out`, `--device`, các cấu hình thực nghiệm lưu trong `run.json` hoặc `selection.json`. Lần chạy mới nên có thư mục riêng. Với model khác, dùng `--help` và README phù hợp để chọn giữa test nhanh và train thật.

**Web catalog:** bước khởi động và kiểm trên bản có plugin đã cài:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\movie-app\jellyfin\start.ps1
python -B movie-app/jellyfin/catalog.py smoke
```

Mở `http://127.0.0.1:18096/web/index.html?gr2=en#/home`. Nếu cần chuẩn bị máy mới, đọc [`movie-app/README.md`](movie-app/README.md) và [`screenharbour/README.md`](movie-app/screenharbour/README.md) để import, tạo viewer qua lệnh `viewer-password`, build `node movie-app/screenharbour/prepare.mjs --server`, chụp test sandbox 18097, cài plugin, rồi chạy `python -B movie-app/screenharbour/test-local-viewer.py --server --sandbox`. Cài plugin vào demo 18096 sau khi sandbox đạt. README có lệnh rollback và điều kiện đối chiếu extension.

**TMDB fixture:**

```powershell
python -m pip install -r movie-app/catalog/tmdb/requirements.txt
python -B -X utf8 -m unittest discover -s movie-app/catalog/tmdb -p test_preview.py -v
```

Luồng live dùng `python -B -X utf8 movie-app/catalog/tmdb/collect.py` sau khi thiết lập xác thực cục bộ. Script `save-token.ps1` nhận token ẩn và lưu bằng DPAPI cho tài khoản Windows hiện tại. Bot ưu tiên biến môi trường khi có. Thiết lập chi tiết trong [`README TMDB`](movie-app/catalog/tmdb/README.md).

### Những gì kiểm được ngày 07/12 và trạng thái tái chạy

| Hạng mục | Bằng chứng |
| --- | --- |
| Mã Python của prototype, tích hợp và bot | Kiểm cú pháp trong bộ nhớ **25 tệp**, đạt. |
| TMDB fixture | Chạy lại unittest, **11/11 đạt**. Lượt live 20/20 là từ báo cáo ngày 29/11, không dùng API để chạy lại trong lượt bàn giao. |
| Dịch vụ local | Thử TCP loopback 7474, 7687, 8501, 18096 và 18097, chưa cổng nào nhận kết nối lúc kiểm tra. Chưa chạy lại Neo4j, Streamlit hoặc Chromium live trong lượt này. |
| Mô hình | Có tệp chấm và top 10 lưu từ các run. Đã đọc và đối chiếu bảng kết quả, cấu hình, cohort và các mốc. Chưa tái huấn luyện hoặc xuất bảng metric mới trong lượt này. |
| Tệp bàn giao | `HANDOFF_CLAUDE.md` là tệp mới của lượt này. Do root nằm ngoài Git, dùng đường dẫn và ngày kiểm tra để xác định bản bàn giao. |

**Tên cấu hình cần thiết** `NEO4J_URI`, `NEO4J_USER`, `NEO4J_DATABASE`, `NEO4J_PASSWORD`, `TMDB_API_READ_ACCESS_TOKEN` hoặc `TMDB_API_KEY`, `GR2_JELLYFIN_USER`, `GR2_JELLYFIN_PASSWORD`, `GR2_DOTNET`, `GR2_CHROMIUM`. Thiết lập bằng lời nhắc hoặc biến môi trường của máy đang chạy. Khi đổi máy hoặc đổi tài khoản Windows, tạo lại credential DPAPI cục bộ. Ảnh lịch sử từng hiện khóa API, nên dùng khóa mới khi chia sẻ hoặc đổi môi trường và bỏ các ảnh chứa khóa khỏi gói chuyển.

## 8. Cách làm việc người dùng đã yêu cầu

**Yêu cầu trực tiếp**

- Giải thích tiếng Việt, mạch lạc và dễ hiểu với người có nền IT cơ bản. Khi dạy, đọc phần **Read** trên [GraphAcademy](https://graphacademy.neo4j.com/) rồi giảng lại bằng ví dụ thực tế. Người dùng đã yêu cầu bỏ video. Đối với mô hình, giải thích nó thuộc loại gì, học từ dữ liệu gì, xây như thế nào và dùng ở đâu.
- Làm sản phẩm trước, báo cáo ghi lại việc đã làm. Khi cần tăng chất lượng, ưu tiên **chất lượng gợi ý bên trong**. Làm kỹ theo từng bước và đưa bằng chứng kiểm tra, hạn chế đếm phần trăm theo cảm tính.
- Khi sửa báo cáo, dùng Markdown trước nếu đang duyệt nội dung, rồi LaTeX/PDF. Giới thiệu Neo4j NoSQL và Cypher ngắn gọn, chia từng phương pháp thành ý riêng. Mục giới thiệu nói “gợi ý những phim phù hợp”, chi tiết top 10 đặt ở thiết kế Home hoặc phần đánh giá. Không cần trình bày Streamlit như kỹ thuật nghiên cứu. Mỗi nội dung mượn từ bài báo cần có nguồn ngay tại chỗ. Giải thích Recall/NDCG/Precision bằng công thức và ví dụ trước khi đưa số. Đưa ảnh minh chứng vào PDF vì người đọc không có đường dẫn trên máy. Lúc soạn báo cáo tiến độ, người dùng muốn để phân tích sâu vì sao mô hình học sâu thua thuật toán đơn giản sang phần nghiên cứu sau.
- Ưu tiên mã nguồn dự án nằm gọn local và tự chạy được bằng lệnh. Chọn nguồn phần mềm có sẵn, tận dụng Jellyfin và ScreenHarbour. Giao diện web tiếng Anh, bỏ Streaming services, ưu tiên ảnh đủ nét và thống nhất một nguồn. Trì hoãn kho video để tập trung danh mục và gợi ý.
- Khi chia việc trong Codex, người dùng muốn **chat riêng có chuyên môn rõ**. Dùng chat cũ khi họ đang hiểu đúng hạng mục và rảnh, tạo chat mới khi mảng mới hoặc chat cũ đang làm việc khác. Trong lần giao bốn nghiên cứu mô hình, người dùng yêu cầu chọn rõ **GPT‑6.2 Sol** cho các chat Codex. Sang Claude có thể áp dụng ý chia việc và kiểm tra đầu ra, khả năng tạo chat và lựa chọn model phụ thuộc nền tảng mới.

**Giả định làm việc, chờ xác nhận nếu triển khai.** Có thể giữ Neo4j cho tín hiệu người dùng và một lớp chạy Mult‑VAE riêng, sau đó nối với Jellyfin bằng ID. Nên dùng catalog đủ rộng đã có metadata để demo Home và ghi rõ nếu áp dụng giới hạn. Có thể tái lập lại benchmark trước khi nâng mô hình. Người dùng chưa chốt API, cấu trúc lưu trạng thái giữa hai app và cách chọn hàng thể loại trên Home.

## 9. Việc còn thiếu và điểm cần quyết định

- **Phép chấm mới**: công thức Recall đã chốt, Precision đã ghi vào ghi chú. Còn đồng bộ evaluator, bảng kết quả và báo cáo. Có thể chấm các top 10 đã lưu mà không train lại nếu xác minh đúng cohort, nhãn và mã phim. K khác cần danh sách dài tương ứng.
- **Cải thiện mô hình**: chọn giữa tinh chỉnh Mult‑VAE trên Kion, tái lập trên MovieLens‑20M và bổ sung một mô hình theo thứ tự như SASRec/eSASRec. Tăng tổng lượt dữ liệu và tăng lịch sử của từng người là hai can thiệp khác nhau. Giữ nguyên bài test để xác định thay đổi nào thực sự giúp. Dữ liệu Kion sau mốc train dành cho validation/test.
- **Tích hợp**: xác nhận điểm nào dùng Neo4j, Jellyfin user ID nối với hồ sơ gợi ý thế nào, khi nào tính điểm lại và ứng dụng dùng fallback gì cho người mới. Hành động mới có thể cập nhật đầu vào hoặc xếp hạng lại ngay. Huấn luyện lại trọng số mô hình là phần riêng, cần định nghĩa trước khi dùng từ “thời gian thực” trong báo cáo.
- **Kho phim và TMDB**: cần xác nhận cách chuyển 20 phim preview vào manifest, mở rộng theo đợt và ngưỡng cần duyệt. Mọi dữ liệu video, phương án lưu trữ, thanh toán và tính năng phát thật đang hoãn theo yêu cầu.
- **Học vụ**: tình trạng đã nộp/chấm, deck cuối cùng và yêu cầu kỳ tiếp theo còn cần người dùng xác nhận khi có liên quan. Giữ riêng ảnh chủ đề VoiceRAG, đó là câu hỏi về một đề tài khác trong hội thoại, không phải hướng của dự án gợi ý phim này.

## 10. Năm bước tiếp theo đề xuất

| Ưu tiên | Việc | Tiêu chí đạt |
| --- | --- | --- |
| 1 | **Chấm lại cùng giao thức.** Dùng các top 10 đã lưu, đối chiếu danh mục, mã băm cohort, danh sách phim loại và điều kiện đánh giá theo từng nhãn. Bổ sung Recall mới và Precision@10 bên cạnh NDCG. | Có tệp kết quả mới và bảng cũ giữ được để truy vết. Ví dụ kiểm thử xác nhận 2/3 khi có 3 đáp án và 2/10 khi có hơn 10 đáp án. Mult‑VAE trên danh sách cũ khớp 13,00% Recall mới và 2,95% Precision cho nhãn lượt xem. |
| 2 | **Làm bộ gợi ý có thể gọi được.** Đọc checkpoint Mult‑VAE và map ID, nhận lịch sử và trả điểm cho ứng viên theo `item_id` Kion. Đo trên validation đủ trước khi đổi cấu hình. Nếu có thời gian, kiểm riêng huấn luyện có ngân sách dài hơn và lưu kết quả dưới run khác. | Các ID khớp với artifact, lọc phim đã xem đúng, có hành vi khi thiếu lịch sử hoặc ID. Có ví dụ thành công và thất bại, tài liệu ghi rõ checkpoint, phiên bản metric và độ trễ. |
| 3 | **Chuẩn hóa danh mục demo cho web.** Đưa một lô TMDB đã duyệt qua manifest và cài thử trên sandbox 18097. Giữ ánh xạ Kion–Jellyfin ổn định. | Mở đúng phim bằng cả tìm kiếm và link từ gợi ý, ảnh đúng phim và đủ nét trên Home/chi tiết, trạng thái `No video available` hoạt động, nhập lại không đổi map ID. |
| 4 | **Nối gợi ý vào Home.** Luồng mới chọn thể loại hoặc bỏ qua. Hồ sơ có lịch sử nhận một hàng gợi ý tổng và các hàng thể loại theo thiết kế. Theo dõi nguồn điểm để demo giải thích được. | Hai hồ sơ nhận danh sách khác nhau khi đầu vào khác nhau, phim trúng mở đúng ID, phim đã tương tác rời hàng khám phá theo quy tắc đã chọn, tải lại giữ trạng thái. Có ảnh hoặc video demo ngắn. |
| 5 | **Cập nhật báo cáo và slide sau khi có kết quả.** Nêu rõ bản chạy thật, nguồn bài báo, vai trò dữ liệu, công thức metric, kết quả theo nhóm và giới hạn. | Markdown được duyệt, PDF đọc độc lập với ảnh minh chứng, số liệu đúng JSON, phần nghiên cứu tiếp theo bám vào kết quả và ứng dụng đã kiểm tra. |

Thứ tự này ưu tiên bảo toàn và tái lập bằng chứng. Nếu mốc sắp tới là trình diễn app, có thể ưu tiên danh mục và luồng Home sau khi khóa bảng điểm hiện thời. Công việc trên là đề xuất để Claude lập kế hoạch cùng người dùng.

## Bộ tệp cần chuyển kèm

**Nếu Claude có thể đọc workspace local:** mở đúng thư mục gốc và gửi tệp này trước. Với Claude chỉ có giao diện web, gửi theo các nhóm vừa đủ cho việc tiếp theo:

1. **Hồ sơ đọc trước:** `HANDOFF_CLAUDE.md`, `HANDOFF.md` để xem lịch sử, `khao-sat-phuong-phap-va-danh-gia.md`, `prototype-kion/README.md`, `prototype-kion/GHI_CHU_RECALL_AT_K.md`, `prototype-kion/BAO_CAO_TIEN_DO.md`, `movie-app/README.md`. Thêm bản đề xuất Astra nếu cần xem nguyên văn. Bản tóm tắt của đề xuất đã có ở trên.
2. **Để đánh giá và sửa mô hình:** các `.py`, `.ps1`, `.cypher` và requirements dưới `prototype-kion/`. Kèm `data/kion-learning/data_en.zip`, `items_en.csv`, bộ mẫu và README. Chuyển JSON kết quả, `itemknn_neighbors.npz`, top 10 validation/test và file lựa chọn cấu hình từ `ease`, `bpr_mf/kion_cuda`, `mult_vae/kion`, `lightgcl/kion` và `lightgcn_benchmark`. Nếu dùng theo dõi ổn định Mult‑VAE, kèm các top 10 ở `mult_vae/seed_43` và `seed_44`. Bảng hiện tại còn dùng embedding LightGCN tham chiếu. Giữ artifact đó nếu chạy nguyên benchmark chung. Để chấm lại từ các danh sách xếp hạng đã tải đủ, có thể bỏ ma trận EASE `inverse_lower.npy` khoảng 532 MB và nhiều checkpoint trung gian. Nếu chạy suy luận hoặc huấn luyện tiếp, chuyển checkpoint Mult‑VAE `results/mult_vae/kion/trial_01/best.pt`, map/catalog và cấu hình đi cùng. Thêm MovieLens‑1M nếu Claude được giao chạy thử ngoài Kion.
3. **Để tiếp tục làm web:** `movie-app/catalog/` gồm manifest, ảnh, mã export và bot TMDB, mã cùng README trong `movie-app/jellyfin/` và `movie-app/screenharbour/`. Chuyển ảnh live của TMDB nếu cần dùng kết quả đã lấy. Chuyển bốn kho source hoặc dựng lại đúng commit khi cần sửa upstream. Nếu chỉ nghiên cứu mô hình, phần web có thể nằm ngoài gói nhẹ.
4. **Để làm báo cáo:** PDF tiến độ, `outputs/bao-cao-qua-trinh-graduation-research-2/` đầy đủ, `report-evidence/`, slide ngày 30/11 và bản kế hoạch nếu cần đối chiếu. Dùng các ảnh demo đã chuẩn bị, tránh gom toàn bộ ảnh chụp màn hình của chat.

Gói chia sẻ chỉ cần mã, dữ liệu được phép chuyển, kết quả và hướng dẫn. Loại mật khẩu, token, `.env` có giá trị, credential DPAPI, thư mục runtime có database và phiên, hồ sơ trình duyệt, log có thông tin xác thực và ảnh lịch sử chứa khóa. `incomplete-do-not-use`, cache build, `node_modules`, runtime có thể dựng lại và các checkpoint không liên quan cũng có thể bỏ để giữ gói gọn.
