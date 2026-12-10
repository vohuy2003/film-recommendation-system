# Khảo sát bước đầu: phương pháp gợi ý phim và cách đánh giá

Cập nhật: 29/10/2026. Đây là **khảo sát có chọn lọc**, không phải danh sách đầy đủ mọi mô hình mới nhất, chưa có thực nghiệm của đồ án. Các kết quả do tác giả bài báo công bố **không** được xem là kết quả trên dữ liệu hoặc cấu hình của chúng ta.

## Kết luận nhanh

1. Hai loại dữ liệu đang có tạo ra **hai câu hỏi khác nhau**: MovieLens-1M có điểm sao, phù hợp thử gợi ý phim có khả năng được chấm cao; Kion có lịch sử xem, thời lượng và tỷ lệ xem, phù hợp thử dự đoán phim sẽ được xem tiếp hoặc xem đủ sâu. Một lượt xem không chứng minh người dùng thích phim đó.
2. Neo4j lưu và truy vấn đồ thị, còn thuật toán quyết định xếp hạng. Cần so sánh ít nhất một cách dựa trên đường nối trong Neo4j với các baseline đơn giản và một model graph. Không thể kết luận model sâu tốt hơn chỉ vì một bảng ghép số từ nhiều bài báo.
3. Lộ trình hợp lý: **Popularity → ItemKNN/EASE → truy vấn quan hệ trong Neo4j → LightGCN**. Bài báo 2025–2026 giúp chọn câu hỏi nghiên cứu sau đó, không buộc phải triển khai ngay toàn bộ kiến trúc của họ.
4. Chất lượng cần đo bằng **cùng dữ liệu, cùng mốc thời gian, cùng tập phim ứng viên, cùng quy tắc lọc, cùng metric**. Cần báo cả độ trễ cập nhật gợi ý và các giới hạn của dữ liệu quan sát được.

## 1. Các hướng phương pháp đáng đọc

| Hướng | Ý chính | Dữ liệu phù hợp | Vai trò đề xuất |
|---|---|---|---|
| **Popularity / ItemKNN / EASE** | Gợi ý phim phổ biến hoặc phim hay đi cùng nhau trong lịch sử; EASE là mô hình tuyến tính cho dữ liệu tương tác thưa. | MovieLens và Kion, nhưng xử lý điểm sao và lượt xem khác nhau. | Baseline bắt buộc. Nếu mô hình phức tạp không vượt được chúng, cần giải thích. [EASE, WWW 2019](https://arxiv.org/abs/1905.03375). |
| **Graph traversal trong Neo4j** | Tìm người cùng tương tác/phim cùng thể loại và các phim ứng viên qua đường nối; dùng quy tắc xếp hạng rõ ràng. | Cả hai; trên Kion hiện có thể thử `User-[:WATCHED]->Movie`. | Thể hiện vai trò **Graph Database** và cho phép giải thích vì sao một phim thành ứng viên. Đây là thiết kế hệ thống của ta, chưa phải một model học sâu. |
| **LightGCN** (SIGIR 2020) | Lan truyền biểu diễn trên đồ thị hai phía người dùng–phim, học để xếp hạng. | Rating chuyển thành tín hiệu tương tác có định nghĩa rõ, hoặc implicit watch. | Model graph nền tảng để học và so sánh; không phải “mới nhất”. [Bài báo gốc](https://arxiv.org/abs/2002.02126). |
| **Gợi ý có tính mức độ xem và thứ tự xem** (RecSys 2025) | Bài *Beyond Immediate Click* của nhóm Prime Video dùng lịch sử theo thứ tự và tín hiệu mức độ xem, tối ưu nhiều mục tiêu hơn một cú bấm. | Gợi ý ý tưởng cho Kion vì có thời gian, `total_dur`, `watched_pct`; tuy nhiên Kion công khai không có đầy đủ log hiển thị phim, phiên xem hay nhãn như dữ liệu riêng trong bài. | **Đọc để đặt câu hỏi nghiên cứu**, không chép kiến trúc Transformer/MoE nguyên vẹn và không so trực tiếp số báo cáo. [Bài báo gốc](https://doi.org/10.1145/3705328.3748076). |
| **GSPRec** (RecSys 2026) | Kết hợp cấu trúc user–item với quan hệ giữa các phim xuất hiện gần nhau trong chuỗi tương tác và graph spectral filtering. | Chỉ có ý nghĩa nếu thứ tự xem mang thông tin thật; cần kiểm tra hạn chế của timestamp Kion và MovieLens trước. | Hướng mới để đọc sâu khi muốn nghiên cứu **cách dựng đồ thị**. Không mặc định sẽ triển khai. [Chương trình RecSys 2026](https://recsys.acm.org/recsys26/session-6/), [bản tác giả](https://arxiv.org/abs/2505.11552). |
| **SSPRec / continual graph recommendation** (RecSys 2026) | Nghiên cứu cập nhật model khi đồ thị thay đổi, đồng thời giữ kiến thức cũ. | Dòng tương tác theo thời gian; muốn tái hiện phải định nghĩa dữ liệu đến theo nhiều đợt. | Hướng tham khảo để hiểu bài toán “real-time” ở mức **model**. Trên ứng dụng hiện dự kiến cập nhật danh sách bằng truy vấn/rerank và huấn luyện lại model theo đợt. [Chương trình RecSys 2026](https://recsys.acm.org/recsys26/session-6/). |

**Vì sao không chọn một mô hình 2026 ngay?** Một phương pháp mới có thể giải bài toán khác hẳn (chuỗi dài, nội dung đa phương tiện, cập nhật model liên tục). Thầy đã nhắc mỗi kiểu dữ liệu cần cách khai thác riêng. Chúng ta cần xác định câu hỏi và dựng baseline trước, rồi mới biết phương pháp mới nào giải đúng điểm yếu của hệ thống. Đây là **đề xuất phương pháp làm việc**, chưa phải quyết định cuối của người dùng hoặc thầy.

**Liên hệ với Kion:** [README của nhóm phát hành](https://github.com/irsafilo/KION_DATASET) mô tả 5.476.251 tương tác/962.179 người dùng/15.706 nội dung, trung bình khoảng 5,69 tương tác một người. Dữ liệu có thời gian, thời lượng, tỷ lệ xem và metadata phim. Mẫu 500 người đang nằm trong Neo4j được chọn từ nhóm có ít nhất 5 tương tác phim để dễ học truy vấn; không đại diện cho phân bố toàn bộ Kion. Script tạo mẫu chọn người theo toàn bộ lịch sử, vì thế **không dùng mẫu này để công bố đánh giá dự đoán tương lai**.

## 2. Đánh giá: trước tiên xác định dự đoán điều gì

| Bộ dữ liệu | Câu hỏi đánh giá khả dĩ | Nhãn đúng được đề xuất để thử | Điều chưa được phép suy ra |
|---|---|---|---|
| **MovieLens-1M** | Từ lịch sử đến một thời điểm, top 10 phim nào sẽ được người dùng đánh giá cao về sau? | Có thể thử quy tắc rating `>= 4` sao là positive; phải ghi rõ đây là **quy ước thực nghiệm** và kiểm tra độ nhạy với ngưỡng. | Rating là phản hồi sau khi đã thấy/xem phim; không phải nhật ký xem liên tục hay số click. Phim không có rating là **chưa biết**, không tự động là disliked. |
| **Kion đầy đủ** | Từ lịch sử trước một thời điểm, top 10 phim nào người dùng sẽ xem về sau? | Lượt xem tương lai là positive cho **hành vi xem**, không mặc nhiên cho **sự hài lòng**. Có thể tách bài toán phụ “xem đủ sâu” theo `watched_pct`/`total_dur` sau khi kiểm tra thiếu dữ liệu và phân bố. | Không có bằng chứng rằng phim chưa xem đã được hiển thị cho người dùng rồi bị từ chối. Không thể đo CTR hoặc tác động của hệ gợi ý từ dữ liệu này nếu thiếu log hiển thị. |

### Giao thức đề xuất để kiểm tra, chưa triển khai

1. **Chia thời gian trước khi tạo đặc trưng.** Chọn hai mốc thời gian toàn cục: trước mốc một là train, khoảng tiếp theo là validation, phần sau là test. Mọi node/cạnh/độ phổ biến/item similarity dùng để gợi ý tại một mốc chỉ được xây bằng dữ liệu đã có trước mốc ấy. Công bố mốc, số user/item và số positive ở mỗi phần. Với Kion, làm trên dữ liệu gốc đầy đủ, rồi mới chọn tập người dùng hợp lệ cho phép đo; không lấy mẫu 500 người đã chọn bằng toàn bộ lịch sử. [Time to Split, RecSys 2025](https://arxiv.org/abs/2507.16289) cho thấy cách chia có thể làm đổi thứ hạng mô hình.
2. **Đánh giá cùng một tập ứng viên.** Với từng user đủ điều kiện, cho mọi phương pháp xếp hạng toàn bộ phim khả dụng mà user chưa tương tác trước thời điểm đánh giá; lọc như nhau và nêu cách xử lý phim mới. Nếu buộc phải lấy mẫu ứng viên, phải công bố quy tắc và không so số đó với bài dùng toàn bộ catalog. [Widespread Flaws, RecSys 2023](https://arxiv.org/abs/2307.14951) chỉ ra việc lấy mẫu phim âm khi test có thể đổi thứ hạng phương pháp.
3. **Metric chính:** `Recall@10` = trong các phim positive tương lai, bao nhiêu phim lọt top 10; `NDCG@10` = các phim positive có xuất hiện gần đầu danh sách không. Có thể báo `MAP@10` nếu muốn đối chiếu cách chấm của thử thách Kion, nhưng điểm leaderboard trên tập test riêng **không so trực tiếp** với phép chia của ta. Chỉ dùng `RMSE/MAE` nếu đặt **bài toán dự đoán số sao**, không lấy chúng làm thước đo chính cho trải nghiệm gợi ý top 10.
4. **Baseline và độ công bằng:** tối thiểu popularity, ItemKNN hoặc EASE, truy vấn graph/rerank, LightGCN. Mỗi phương pháp dùng cùng tập train/validation/test; chọn tham số bằng validation, khóa test đến cuối; lưu seed, code và cấu hình. Đánh giá riêng người dùng có lịch sử và người dùng mới/ít lịch sử. Bài [Mind the Metric, SIGIR 2026 — repo tác giả](https://github.com/sisinflab/Mind_the_Metric_SIGIR-26/) ghi nhận cả lỗi tính Recall/NDCG và kết luận quá mạnh khi baseline chưa được tuning công bằng.
5. **Ngoài độ chính xác:** báo tỷ lệ phim trong catalog từng được gợi ý (coverage), mức lệ thuộc phim quá phổ biến, thời gian huấn luyện, thời gian truy vấn, và độ trễ từ một hành động mới trên ứng dụng đến danh sách mới. Kiểm tra bằng kịch bản nghiệp vụ: phim đã bấm `Xem phim` không còn trong mục “phim mới”; `Yêu thích` và `WATCHED` không bị đánh đồng; lý do gợi ý phải có đường nối thật. Đây là hai lớp đánh giá khác nhau: **offline trên dữ liệu lịch sử** và **kiểm thử hành vi/độ trễ của ứng dụng**. Chưa có phép đo nào được thực hiện.

### Hai cảnh báo quan trọng khi trình bày kết quả

- [Nghiên cứu MovieLens, 2023](https://arxiv.org/abs/2307.09985) chỉ ra kết quả tốt trên MovieLens có thể không chuyển nguyên sang một dịch vụ xem phim vì cách người dùng tạo rating khác hành vi xem thường ngày.
- [On the Convergent Validity..., RecSys 2026](https://arxiv.org/abs/2607.25097) cho thấy **không có một thiết kế đánh giá offline tốt nhất cho mọi dữ liệu và mục tiêu**. Vì vậy phải viết rõ câu hỏi, nhãn, tập ứng viên và giới hạn; không chọn metric chỉ để được điểm cao.

## 3. Đề xuất cách nói ngắn với thầy

> Em đã có hai nguồn dữ liệu khác bản chất: MovieLens-1M là điểm sao và Kion là lịch sử xem có thông tin thời lượng. Em sẽ học cách truy vấn quan hệ trên mẫu nhỏ trước. Song song, em khảo sát baseline đơn giản, LightGCN và các hướng gần đây về mức độ xem/đồ thị theo thời gian. Khi đánh giá, em sẽ xác định riêng mục tiêu trên từng bộ dữ liệu, chia train–validation–test theo thời gian, so các phương pháp trên cùng tập ứng viên và báo Recall@10, NDCG@10 cùng độ trễ cập nhật. Hiện đây là **thiết kế thực nghiệm**, chưa phải kết quả chạy mô hình.

## 4. Trạng thái sau khảo sát này

- **Đã làm trong lượt này:** đọc nguồn gốc cho các hướng 2019–2026 và phương pháp đánh giá; đối chiếu README Kion cùng script mẫu trong workspace; lập đề xuất giao thức và cảnh báo.
- **Chưa làm:** khảo sát hệ thống toàn bộ paper mới, chốt model nghiên cứu, kiểm tra chất lượng/thiếu dữ liệu Kion theo thống kê đầy đủ, cài/chạy model, chia tập, tính metric, đo độ trễ, viết kết quả cho thầy. Không ghi bất kỳ con số benchmark nào như kết quả đồ án.
- **Quyết định cần tiếp theo:** chọn câu hỏi thực nghiệm chính: dự đoán **rating cao** trên MovieLens, **xem tiếp** trên Kion, hay cả hai như hai thí nghiệm tách biệt. Quyết định này ảnh hưởng trực tiếp đến nhãn, baseline và cách giải thích kết quả.

## 5. Đọc kỹ cách bài *Beyond Immediate Click* (RecSys 2025) đánh giá

Nguồn chính: [Jiang và cộng sự, ACM RecSys 2025, DOI 10.1145/3705328.3748076](https://doi.org/10.1145/3705328.3748076), đặc biệt mục 4 và các bảng 2–8. Nội dung dưới đây là **mô tả cách tác giả đánh giá**, không phải giao thức đã chọn cho đồ án của ta.

### Họ làm bài kiểm tra như thế nào?

1. **Dữ liệu:** dữ liệu riêng của Prime Video thu trong tháng 11/2024, gồm khoảng **1 triệu người dùng được chọn ngẫu nhiên** và **7.244.982 chuỗi hành vi**. Bộ này không phải Kion và không được công bố như một dataset có thể tải về trong nguồn đã đọc.
2. **Chia tập:** chia **ngẫu nhiên theo người dùng** thành train 80%, validation 10%, test 10%; người ở các tập không trùng nhau. Bên trong mỗi chuỗi, phim được xem kế tiếp là đáp án. **Đây không phải phép chia theo mốc thời gian toàn cục** mà chúng ta đang cân nhắc cho Kion.
3. **Mỗi câu hỏi test:** hệ thống thấy lịch sử xem, rồi phải xếp hạng **1 phim thực sự được xem kế tiếp** cùng **20 phim “âm” được lấy mẫu**. Như vậy mỗi lần test chỉ so **21 ứng viên**, không phải toàn bộ kho phim của Prime Video. Tác giả thử hai kiểu tập âm lúc test: kiểu thông thường và kiểu khó hơn có xét mức độ xem của từng người (PHNS-enabled).
4. **Đối thủ:** BST là baseline chính; thêm SASRec và GRU4Rec. Ngoài so model hoàn chỉnh, tác giả lần lượt bật/tắt các phần trong chính model: chuyên gia theo chuỗi ngắn/dài (MoE), huấn luyện nhiều mục tiêu (MTL), trọng số theo mức độ xem (PL) và cách chọn phim âm khó (PHNS). Đây là *ablation study*: kiểm tra từng bộ phận có ích không.
5. **Chỉ số:** `NDCG@1` (phim thật có đứng đầu không), `NDCG@5` (đứng gần đầu mức nào), `Recall@5` (phim thật có lọt top 5 không), `MRR@5` (thứ hạng phim thật). Tác giả còn dùng paired t-test và Wilcoxon để kiểm tra khác biệt về `NDCG@1`.

### Kết quả tiêu biểu từ bảng 4 của tác giả

| Cách chọn 20 phim âm ở test | BST baseline: NDCG@1 | Model đầy đủ: NDCG@1 | BST baseline: Recall@5 | Model đầy đủ: Recall@5 |
|---|---:|---:|---:|---:|
| Tập âm thông thường | 0,7094 | **0,7235** | 0,9551 | **0,9589** |
| Tập âm khó hơn (PHNS-enabled) | 0,5862 | **0,6065** | 0,9300 | **0,9356** |

**Cách hiểu:** trên **bài test của chính họ**, model đưa đúng phim lên vị trí đầu thường xuyên hơn BST một chút, kể cả khi phải phân biệt với các phim âm khó hơn. Điểm `Recall@5` cao vì mỗi câu hỏi chỉ có 21 phim để xếp; **không** có nghĩa là gợi ý top 5 giữa toàn bộ catalog sẽ đúng khoảng 94–96%.

Bảng 6 cho thấy một điều thú vị: khi train không dùng âm khó, điểm trên bài test dễ hơn có thể cao, nhưng tụt mạnh trên bài test âm khó. Train với mức PHNS trung bình cho kết quả cân bằng hơn. Bảng 5 kiểm tra mục tiêu dự đoán **3 phim tiếp theo**: gán trọng số cao hơn cho phim gần nhất nhìn chung tốt hơn việc gán trọng số bằng nhau; cải thiện so với chỉ học phim tiếp theo là nhỏ ở một số cấu hình. Đây đều là kết quả **do tác giả báo cáo** trên dữ liệu riêng.

### Điểm cần phản biện hoặc không thể sao chép nguyên cho Kion

- **Split khác mục tiêu của ta.** Chia theo người dùng tránh trùng người giữa train/test, nhưng không mô phỏng đúng câu hỏi “hệ thống đến ngày T biết gì rồi dự đoán những ngày sau T?”. Nếu đồ án nhắm cập nhật theo thời gian, cần đánh giá theo timeline hoặc ít nhất báo cả một thí nghiệm thời gian. Cách chia theo thời gian ở mục 2 của tài liệu này là **đề xuất cho ta**, không phải mô tả bài 2025.
- **20 âm lấy mẫu làm bài toán xếp hạng nhỏ hơn nhiều.** Không so các con số `NDCG/Recall` này với kết quả full-catalog hoặc một quy tắc lấy âm khác. Ngay trong bài, đổi tập âm từ dễ sang khó khiến điểm giảm đáng kể.
- **Dữ liệu Kion công khai không giống dữ liệu Prime Video trong bài.** Kion có ngày xem gần nhất, tổng thời lượng và tỷ lệ xem theo cặp user–item; thiếu log phim đã hiển thị nhưng không được chọn và không có nhãn CTR tương ứng. Vì vậy không thể tái hiện đúng toàn bộ ba nhiệm vụ CTR/ranking/completion của bài chỉ từ CSV Kion. Kion cũng có lịch sử trung bình ngắn; model dùng cửa sổ 7 và 20 phim sẽ không phù hợp với phần lớn người dùng nếu áp máy móc.
- **Phạm vi baseline:** tác giả so mạnh nhất với BST và thêm hai model chuỗi. Với đồ án đặt Graph Database làm trọng tâm, ta còn cần baseline truy vấn đồ thị, item-based và có thể LightGCN trên **cùng tập đánh giá của ta**. Không viện dẫn bài này làm bằng chứng nó hơn LightGCN hoặc Neo4j vì bài không kiểm tra điều ấy.
- **Một bất nhất nhỏ trong văn bản:** phần diễn giải bảng 7 ghi `Recall@5 = 0,9456` cho cấu hình tốt nhất khi PHNS-enabled, nhưng bảng 7 ghi `0,9356` (trùng bảng 4). Nếu dùng số liệu, nên trích từ bảng và nêu bất nhất này; không suy đoán giá trị nào là đúng nếu chưa xác nhận từ tác giả.

**Ý tưởng có thể học từ bài mà chưa cần dựng MoE:** dùng `watched_pct`/`total_dur` của Kion để phân biệt “đã bấm xem” với “xem đủ sâu”, rồi so với một baseline chỉ dùng cạnh `WATCHED`. Đây mới là **giả thuyết nghiên cứu đề xuất**. Muốn kiểm tra phải định nghĩa mức độ xem, xem phân bố/giá trị thiếu, chia dữ liệu hợp lệ và chạy thực nghiệm; hiện chưa làm.

## 6. Danh mục bài báo để đọc tiếp

Danh mục này giúp tìm lại tài liệu; **được ghi tên không có nghĩa là đã triển khai hoặc đã kiểm chứng kết quả trên dữ liệu của đồ án**.

| Ưu tiên | Bài báo / nguồn | Dùng để tìm hiểu | Trạng thái trong dự án |
|---|---|---|---|
| Đọc sâu sau | [*Beyond Immediate Click: Engagement-Aware and MoE-Enhanced Transformers for Sequential Movie Recommendation* (RecSys 2025)](https://doi.org/10.1145/3705328.3748076) | Gợi ý theo thứ tự xem và mức độ xem; cách tác giả đánh giá. | Đã phân tích **phần đánh giá** ở mục 5; chưa đọc/kiểm chứng toàn bộ mô hình, chưa tái hiện. |
| Nền tảng model graph | [*LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation* (SIGIR 2020)](https://arxiv.org/abs/2002.02126) | Mô hình gợi ý dựa trên đồ thị người dùng–phim. | Đã ghi vào roadmap; chưa triển khai hoặc đánh giá. |
| Baseline | [*Embarrassingly Shallow Autoencoders for Sparse Data* (EASE, WWW 2019)](https://arxiv.org/abs/1905.03375) | Đối chứng đơn giản nhưng mạnh cho dữ liệu tương tác thưa. | Đã khảo sát sơ bộ; chưa triển khai. |
| Thiết kế đánh giá | [*Widespread Flaws in Offline Evaluation of Recommender Systems* (RecSys 2023)](https://arxiv.org/abs/2307.14951) | Rủi ro trong đánh giá offline và so sánh mô hình. | Đã rút ra cảnh báo ở mục 2; cần đọc toàn văn trước khi trích dẫn chính thức. |
| Thiết kế đánh giá | [*Time to Split: Exploring Data Splitting Strategies for Offline Evaluation of Sequential Recommenders* (RecSys 2025)](https://arxiv.org/abs/2507.16289) | Cách chia dữ liệu theo thời gian ảnh hưởng kết luận. | Đã rút ra cảnh báo ở mục 2; cần đọc toàn văn trước khi trích dẫn chính thức. |
| Ứng viên nghiên cứu | [GSPRec (RecSys 2026)](https://arxiv.org/abs/2505.11552), [SSPRec (RecSys 2026)](https://recsys.acm.org/recsys26/session-6/) | Khai thác cấu trúc đồ thị và cập nhật mô hình theo thời gian. | Mới khảo sát ở mức ý tưởng; chưa chọn làm model của đồ án. |

Tài liệu `do-an-tot-nghiep-tu-van.tex` do Claude soạn trước đây còn nêu KGAT, NGCF, SimGCL, SGL, UltraGCN và các bài khác. Đây là **danh sách tham khảo cũ**, chưa được rà soát đầy đủ trong khảo sát hiện tại; không coi bảng xếp hạng ghép từ nhiều paper trong đó là kết quả so sánh công bằng.
