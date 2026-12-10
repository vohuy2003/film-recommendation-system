# Bàn giao dự án đồ án tốt nghiệp cho Antigravity

Cập nhật: 27/10/2026. Ngôn ngữ làm việc: tiếng Việt. Tài liệu này ghi lại **điều đã xác minh**, **điều người dùng đã nói** và **điều mới ở mức dự kiến**; ba loại thông tin này không được đánh đồng.

## Đọc trước

- **Mục tiêu:** một người thực hiện đồ án về hệ gợi ý phim có Graph Database làm thành phần trung tâm. Sản phẩm cần dùng được và trình diễn được; về dài hạn có nghiên cứu, so sánh phương pháp và bảo vệ trước hội đồng. Người dùng có khoảng 12 tháng và muốn làm kỹ, nhưng hiện đang **học Neo4j/Cypher từ nền tảng**, chưa muốn nhảy sang mô hình AI.
- **Trạng thái thực tế:** đã có MovieLens-1M, Kion đầy đủ và mẫu Kion nhỏ; đã cài Neo4j Desktop và từng nhập thành công mẫu 500 người dùng, 2.118 phim, 6.608 quan hệ `WATCHED` vào instance `kion-learning`. Kết quả nhập được xác nhận bằng ảnh ở thời điểm đó, còn trạng thái cơ sở dữ liệu **hiện tại chưa kiểm tra lại**. Chưa có mã ứng dụng gợi ý, mô hình LightGCN, API hay phép đánh giá.
- **Bước tiếp theo:** đồng hành học phần *Neo4j Fundamentals → Reading Graphs* của GraphAcademy theo kiểu đọc bài và giảng chậm; sau đó kiểm tra **chỉ đọc** đồ thị Kion tại máy, tập viết vài truy vấn `MATCH` gắn với dữ liệu thật. Đừng tự ý triển khai mô hình hoặc nhập lại dữ liệu.
- **Thư mục dự án chính:** `D:\KING\IT\2026.1\Graduation Research 2`. Đây **không phải Git repository**. Tệp thiết kế hiện hành là `roadmap-giai-doan-1\main.tex`; slide trình thầy hiện hành là `roadmap-giai-doan-1\presentation\de-xuat-graduation-research-2.pptx`.
- **Giới hạn lịch sử:** tôi đọc được toàn bộ lời nhắn người dùng hiện được đưa vào ngữ cảnh, các tệp còn trên máy, cùng một bản tóm tắt ngữ cảnh trước. Nhiều câu trả lời và kết quả công cụ của trợ lý ở các lượt cũ đã bị rút gọn, nên các chi tiết không còn kiểm chứng được được đánh dấu rõ; không suy diễn rằng mọi đề xuất cũ đã được thực hiện.

## 1. Mục tiêu và tiêu chí hoàn thành

### Mục tiêu chung

Đề tài gốc trên hệ thống HUST: **“Hệ khuyến nghị thời gian thực ứng dụng Graph Databases”**. Hướng cụ thể hóa đã chọn là **gợi ý phim cá nhân hóa**. Người dùng muốn vừa hiểu bản chất Graph Database, vừa xây sản phẩm hoàn thiện, rồi phát triển thành đồ án có cơ sở nghiên cứu. Đây là đồ án **solo**, không có người thứ hai cùng thực hiện.

Người dùng từng mô tả hai chặng học vụ: sau mỗi chặng vẫn phải có sản phẩm hoàn thiện ở mức tương ứng; chặng đầu thiên về học và tái hiện, chặng sau thiên về nghiên cứu/phát triển và bảo vệ tốt nghiệp. Riêng **trong slide trình thầy**, người dùng đã yêu cầu gọi chặng đang làm là **“Graduation Research 2”**, dùng từ **“Graph Database”**, và **không nhắc đến “giai đoạn 2”**. Đây là thay đổi **chỉ áp dụng cho slide**, không phải lệnh đổi toàn bộ tệp TeX hay phủ nhận kế hoạch dài hạn.

### Tiêu chí sản phẩm được mô tả trong tài liệu hiện hành — chưa phải thành quả đã có

Tệp `roadmap-giai-doan-1\main.tex` mô tả ứng dụng có các khả năng: tạo/chọn hồ sơ; khám phá và tìm phim; người mới nhận danh sách khởi đầu từ tín hiệu lịch sử của cộng đồng; xem chi tiết phim; bấm `Xem phim` trong luồng phát giả lập để ghi nhận đã xem; thêm/bỏ `Yêu thích`; chọn `Không quan tâm`; có thể chấm/sửa 1–5 sao nhưng không bắt buộc; lưu lịch sử; gợi ý cá nhân hóa cập nhật sau hành động; loại phim đã xem khỏi danh sách phim *mới*; giải thích gợi ý bằng quan hệ có thật. Chỉ mở trang phim là tín hiệu quan tâm yếu, **không đồng nghĩa** đã xem hoặc đã thích. Mẫu Kion hiện có không chứa sự kiện favorite; ứng dụng sẽ phải tự thu thập tín hiệu này nếu triển khai.

Để coi là hoàn thành sản phẩm ứng với lộ trình hiện hành, cần một bản chạy được, có dữ liệu lưu bền vững, demo được các tình huống người mới/người cũ/không chấm sao/thay đổi hành vi, cùng phép kiểm tra việc danh sách gợi ý cập nhật đúng. Để coi là hoàn thành đồ án cuối, còn cần giao thức đánh giá công bằng, baseline, kết quả có thể tái lập, phân tích giới hạn và báo cáo bảo vệ. **Đây là tiêu chí dự kiến suy ra từ tài liệu và mục tiêu người dùng; chưa có tiêu chí nghiệm thu chính thức của giảng viên/hội đồng trong nguồn đã kiểm tra.**

## 2. Yêu cầu hiện hành và các thay đổi thay thế yêu cầu cũ

1. **Trong lượt bàn giao này:** chỉ tạo hồ sơ bàn giao chính xác; không tiếp tục triển khai tính năng.
2. **Trọng tâm học ngay sau bàn giao:** Graph Database, Neo4j và Cypher trước mô hình học máy. Người dùng đã tạo được node/relationship bằng GUI và nhập CSV, đang học GraphAcademy. Câu hỏi gần nhất trước yêu cầu bàn giao là `MATCH` trong Cypher giống gì trong MySQL; câu trả lời đã nói `MATCH` gần với việc mô tả nguồn và các phép nối trong `FROM`/`JOIN`, `WHERE` là lọc, `RETURN` gần `SELECT`, nhưng đây chỉ là tương tự để học chứ không tương đương hoàn toàn.
3. **Cách học:** người dùng không muốn xem video GraphAcademy nữa; trợ lý đọc phần **Read** của từng bài, giải thích bằng tiếng Việt, đi từng bước và gắn vào đồ thị Kion. Người dùng nói đã học xong bài thực hành mô hình hóa; không tự giả định trạng thái tiến độ được website ghi nhận bằng đúng báo cáo miệng.
4. **Sản phẩm và dữ liệu:** MovieLens-1M được chọn để học gợi ý từ rating và để có benchmark ban đầu. Kion được tải thêm để học dữ liệu xem thực tế hơn và thao tác với Neo4j. Vai trò đánh giá chính thức của Kion so với MovieLens-1M **chưa chốt**. Người dùng cho phép đổi sang dữ liệu khác hay hơn ở phần nghiên cứu sau khi đã nắm nền tảng.
5. **Không áp kế hoạch Claude lớn làm lộ trình hiện tại:** người dùng đã nói kế hoạch ấy gây ngợp ngay sau khi chọn đề tài; yêu cầu viết lại thành lộ trình rõ sản phẩm, chức năng, nguyên liệu/công nghệ/đầu ra từng chặng. Bản TeX mới là tài liệu làm việc hiện hành, nhưng chính bản ấy vẫn là *kế hoạch*, chưa phải bằng chứng đã xây ứng dụng.
6. **Phạm vi slide:** tệp PowerPoint mới đã thay slide cũ về thuật ngữ. Không tự đổi cách gọi trong `main.tex` chỉ vì slide có quy tắc riêng.

## 3. Các quyết định, lý do và phương án đã bỏ/hoãn

| Quyết định đã thể hiện | Lý do/ngữ cảnh | Phương án không dùng ngay |
|---|---|---|
| Chọn bài toán gợi ý **phim** | Dữ liệu sẵn, dễ hình dung và trình diễn; hợp sở thích cân bằng thú vị, khả thi, có demo rõ và “một chút AI” | Chọn ngay lĩnh vực dữ liệu khó hơn khi chưa hiểu phương pháp |
| Lấy **Graph Database/Neo4j** làm thành phần trung tâm | Phù hợp đề tài gốc và giúp thực hành các quan hệ người dùng–phim–thể loại | Xem Neo4j đơn thuần là một mô hình AI; hai thứ có vai trò khác nhau |
| Bắt đầu với mẫu **Kion nhỏ** trong Neo4j | Dễ quan sát mối quan hệ và học truy vấn, không cần toàn bộ hàng triệu tương tác khi mới học | Đưa toàn bộ Kion vào Graph Database ngay để học cú pháp |
| Dùng **MovieLens-1M** cho bài học/baseline ban đầu | Rating và phim sẵn có, vừa sức hơn MovieLens-25M | Ép dùng dữ liệu lớn hoặc giả vờ ML-25M có thông tin phim/dân số học mà nó không cung cấp |
| Ghi nhận `WATCHED`, `FAVORITED`, rating và các tín hiệu khác theo **ý nghĩa riêng** trong sản phẩm dự kiến | Bấm xem không suy ra yêu thích; không đánh giá vẫn có thể cá nhân hóa | Buộc người dùng tự đánh dấu đã xem; coi mở trang phim là xem xong; coi xem là thích |
| `Xem phim` có thể là **phát giả lập** | Cần luồng demo và sự kiện xem rõ ràng; không cần quyền phát toàn bộ phim | Xây nền tảng streaming đầy đủ ở bước đầu |
| Tính phản ứng ngay sau thao tác qua truy vấn/xếp hạng cập nhật từ dữ liệu mới | Embedding LightGCN đã huấn luyện không tự thay đổi sau một sự kiện | Gọi một lượt bấm là “cập nhật GNN thời gian thực” nếu chưa có cơ chế cập nhật thật |
| Học Neo4j/Cypher **trước model** | Người dùng đã thấy có quá nhiều thuật ngữ mới và muốn hiểu từng lớp | Nhảy ngay sang LightGCN, Kafka, Redis, nhiều paper/mô hình |
| Slide tối giản, khoảng 10 trang để thầy hiểu đang làm gì | Buổi trình bày cần vừa đủ, không phô diễn kỹ thuật | Nhồi toàn bộ PDF dài vào slide. Bản slide hiện hành có 8 trang, vẫn trong tinh thần “khoảng 10” |

Những lựa chọn **chỉ mới nằm trong kế hoạch**: LightGCN, PyTorch/PyG, FastAPI, các baseline và các chỉ số đánh giá. Chưa có bằng chứng đã cài, chạy hay huấn luyện chúng. Kafka/Redis, MovieLens-25M và bảng SOTA nhiều paper nằm ở tài liệu Claude cũ, **không phải kiến trúc đã chốt**.

## 4. Những điều đã học qua thử nghiệm, lỗi và điều không nên lặp lại

### Dữ liệu và kế hoạch

- Bảng kết quả MovieLens-1M gom từ nhiều paper trong tài liệu Claude cũ **không thể dùng để tuyên bố phương pháp này hơn phương pháp kia** nếu split, negative sampling, tuning và các điều kiện thực nghiệm khác nhau. Claude đã thừa nhận vấn đề. Khi đánh giá thật, phải chạy các baseline và model trên cùng giao thức, lưu seed, tập train/validation/test và mã tính metric.
- Claude đã thừa nhận mô tả ML-25M cũ gán nhầm các trường như `age`, `gender`, `overview`, `imdbRating`, `poster`. ML-25M không tự cung cấp những trường ấy. Thông tin poster/overview cần nguồn ngoài nếu thật sự dùng, nhưng chưa có bước tích hợp nào được thực hiện.
- Công thức temporal decay trong bản Claude cũ dùng `lambda = 10^-7` với timestamp tính bằng giây, rồi lọc ngưỡng nhỏ; điều này có thể loại dữ liệu nhiều năm trước rất mạnh. Bản TeX cũ **vẫn còn đoạn công thức/mã này**, dù vấn đề đã được nhận ra. **Đừng sao chép nguyên đoạn đó vào pipeline.**
- Bản Claude cũ ghi “2 sinh viên”, không đúng với thực tế một người làm. Người dùng đã nói chỗ này có thể sửa sau nếu nhỏ; đừng lấy bản cũ làm phân công nhân lực hiện hành.
- Bản TeX `do-an-tot-nghiep-tu-van.tex` được sửa **sau** PDF cùng tên (theo thời gian sửa tệp). Do đó PDF cùng tên có thể không phản ánh nguồn mới nhất. Tệp `roadmap-giai-doan-1\lo-trinh-giai-doan-1.pdf` cũng **cũ hơn** `main.tex` và thể hiện câu “đánh dấu đã xem” mà người dùng đã yêu cầu làm rõ thành bấm `Xem phim`/phát giả lập. **Đừng phát tán PDF cũ như bản cuối.** `roadmap-giai-doan-1\build\main.pdf` mới hơn TeX và đã kiểm tra được là 7 trang, nhưng lượt bàn giao này không biên dịch lại.

### Neo4j/Kion

- Người dùng tạo 4 node bài tập ban đầu (`Mai`, `Phim A/B/C`) trong cùng cơ sở dữ liệu. Lần nhập CSV đầu bị lỗi `ConstraintCreationFailed`: Neo4j không thể tạo ràng buộc `Movie(item_id)` vì node `Movie` cũ không có `item_id`. Sau khi người dùng đồng ý xóa **bản nháp cũ**, nhập lại thành công. **Không lặp lại việc nhập dữ liệu học trong cùng database đang chứa node thử khác schema**, và không xóa dữ liệu rộng nếu chưa kiểm tra phạm vi cụ thể.
- Kết quả thành công trong ảnh người dùng đưa: `Movie` 2.118 node, `User` 500 node, `WATCHED` 6.608 relationship; GUI báo 19.823 property trên `WATCHED`. Đây là kết quả **đã thấy lúc nhập**, không chứng minh database hiện còn đúng như vậy.
- CSV Kion có `last_watch_dt` dạng `YYYY-MM-DD`. Import GUI bản người dùng dùng chỉ hiện `datetime`/`datetimelocal`, không có `date`; cuộc trao đổi đi đến dùng kiểu chuỗi cho cột đó. Nếu sau này muốn ngày thực sự trong Neo4j, cần xác minh kiểu đang lưu rồi chuyển bằng truy vấn thích hợp; không mặc định nó đã là Neo4j `date`.
- `sample_interactions.csv` là **tổng hợp theo cặp user–item**, không phải event log từng lần bấm play. Kion không có favorite trong mẫu. `watched_pct` có thể thiếu. Vì vậy **không** dùng các dòng Kion để chứng minh app đã thu thập click/favorite, cũng không suy ra xem là thích hay phim chưa xem là bị ghét.
- Mẫu được chọn có chủ ý từ người dùng đủ tương tác để dễ thấy cạnh chung; **không đại diện cho Kion đầy đủ** và không dùng để công bố kết quả đánh giá nghiên cứu.

### GraphAcademy

- GraphAcademy có dữ liệu/không gian thực hành riêng; ví dụ `Person`–`Movie` trên web **không phải** database Kion cục bộ. Giải thích khi nào đang làm trên website và khi nào trên `kion-learning`.
- Không bắt người dùng ghi nhớ nhiều cú pháp trong một lượt. Họ đã hiểu SQL/MySQL và thuật toán đồ thị cơ bản, nên ví dụ so sánh ngắn (`MATCH` ↔ mẫu quan hệ cần tìm, `WHERE` ↔ điều kiện, `RETURN` ↔ kết quả) hữu ích, nhưng phải nói phần khác biệt.

## 5. Trạng thái thực tế tại thời điểm bàn giao

| Hạng mục | Trạng thái và mức xác minh |
|---|---|
| Chọn đề tài gợi ý phim qua Graph Database | **Đã chốt qua hội thoại.** Chủ đề HUST #77, mã 5427843488022529 ghi trong tài liệu phân loại ban đầu; chưa xác minh lại trạng thái đăng ký trên cổng HUST hôm nay. |
| Lộ trình sản phẩm | **Đã viết** `main.tex`, bản xây cục bộ `build\main.pdf` 7 trang. Đây là thiết kế/ước lượng 24 tuần, không phải tiến độ triển khai. |
| Slide trình thầy | **Đã tạo và kiểm tra cấu trúc tệp:** deck mới 8 slide; deck cũ 10 slide là bản trước chỉnh thuật ngữ. Chưa kiểm tra lại người dùng đã trình bày hay thầy phê duyệt chưa. |
| MovieLens-1M | **Đã tải và kiểm tra tệp:** 1.000.209 ratings, 6.040 dòng users, 3.883 dòng movies. Zip/MD5 đã được kiểm tra ở lượt trước theo tóm tắt lịch sử, nhưng lượt này không tính lại hash. |
| Kion đầy đủ và mẫu | **Đã tải, có README và script tạo mẫu.** Mẫu hiện có 500 users, 2.118 films, 6.608 interactions; lượt này đã đếm lại dòng CSV. SHA-256 của zip ghi trong README và đã được kiểm tra ở lượt trước, chưa tính lại trong lượt này. |
| Neo4j Desktop/local graph | **Đã từng cài, chạy và import thành công** theo ảnh người dùng. Instance `kion-learning`, database `neo4j`. Trạng thái hiện tại, version engine đang chạy, ràng buộc, index, count và truy vấn thực tế **chưa xác minh lại**. Không thấy bản export database hoặc model import trong thư mục dự án. |
| Học GraphAcademy | **Đang học.** Người dùng báo hoàn tất phần thực hành xây mô hình graph ở Neo4j Fundamentals; đang chuyển sang đọc/truy vấn với `MATCH`. Tiến độ UI/web hôm nay chưa kiểm tra. |
| Baseline gợi ý, LightGCN, web app, API, đánh giá | **Chưa thấy mã hoặc kết quả chạy** trong thư mục dự án. Hiện là đề xuất trong roadmap. |
| Nghiên cứu paper/method mới/dataset/evaluation theo góp ý của thầy | **Đã nêu là hướng cần làm**, chưa có khảo sát và benchmark được xác minh trong bộ tệp hiện tại. Tài liệu Claude cũ có danh sách paper nhưng chứa nhiều giả định cần kiểm chứng. |

## 6. Tệp, thư mục, tài liệu và liên kết quan trọng

### Thư mục dự án chính

`D:\KING\IT\2026.1\Graduation Research 2`

| Đường dẫn tương đối với dự án | Vai trò / lưu ý |
|---|---|
| `HANDOFF.md` | Tài liệu bàn giao này, nguồn định hướng để tiếp quản. |
| `roadmap-giai-doan-1\main.tex` | **Nguồn kế hoạch sản phẩm hiện hành**: mô tả nghiệp vụ, vai trò graph, chức năng, demo và 6 chặng/24 tuần dự kiến. Chưa được thay thuật ngữ “giai đoạn” vì người dùng chỉ yêu cầu sửa slide. |
| `roadmap-giai-doan-1\build\main.pdf` | PDF build gần nhất thấy được, 7 trang và timestamp sau TeX; hữu ích để đọc, nhưng chưa biên dịch lại trong lượt này. |
| `roadmap-giai-doan-1\lo-trinh-giai-doan-1.pdf` | PDF xuất tên đẹp nhưng **cũ** (6 trang, nội dung trước sửa luồng đã xem); không dùng làm bản chuẩn hiện hành. |
| `roadmap-giai-doan-1\presentation\de-xuat-graduation-research-2.pptx` | **Slide hiện hành**, 8 trang, tối giản, dùng “Graduation Research 2” và “Graph Database”. |
| `roadmap-giai-doan-1\presentation\de-xuat-do-an-giai-doan-1.pptx` | Slide cũ, 10 trang, đã bị deck trên thay thế về thuật ngữ. |
| `roadmap-giai-doan-1\.codex-ppt-build\` | Các script và ảnh render khi tạo/chỉnh slide; chỉ chuyển nếu cần sửa/tái tạo deck, không phải kết quả trình bày chính. |
| `data\ml-1m\ratings.dat`, `movies.dat`, `users.dat`, `README` | MovieLens-1M đã giải nén. Dữ liệu rating/thông tin phim/người dùng; nguồn để học/baseline ban đầu. |
| `data\ml-1m.zip`, `data\ml-1m.zip.md5` | Gói tải và checksum MovieLens; xác nhận tệp vẫn còn nếu cần chuyển đầy đủ. |
| `data\kion-learning\README.md` | **Đọc trước khi dùng Kion**: nguồn, ý nghĩa cột, cách lấy mẫu và giới hạn. |
| `data\kion-learning\data_en.zip` | Gói Kion đầy đủ; tệp lớn khoảng 77 MB, chứa nội dung gốc tải về. |
| `data\kion-learning\items_en.csv` | Thông tin phim/nội dung tải riêng, cũng có phần tương ứng trong zip. |
| `data\kion-learning\prepare_sample.py` | **Mã Python duy nhất của quy trình dữ liệu tìm thấy**: tái tạo mẫu Kion từ zip bằng `pandas`, seed 42. |
| `data\kion-learning\sample_films.csv`, `sample_interactions.csv`, `sample_manifest.json` | Hai CSV mẫu đã đưa vào Neo4j và thống kê để đối chiếu. |
| `data\kion-learning\incomplete-do-not-use\` | Các lần tải hỏng/chưa đủ. **Không dùng, không cần chuyển.** |
| `tools\neo4j-desktop-2.3.0-x64.exe` | Bộ cài Neo4j Desktop đã tải; không phải source app. Không cần chuyển nếu máy Antigravity đã có Neo4j. |
| `do-an-tot-nghiep-tu-van.tex`, `do-an-tot-nghiep-tu-van.pdf`, `build\` | Tài liệu nghiên cứu/lộ trình **Claude cũ**; đọc để hiểu ý tưởng và lỗi, không coi là đặc tả được duyệt. PDF cũ hơn TeX, chưa đồng bộ. |

### Bên ngoài thư mục dự án

- `C:\Users\ADMIN\Downloads\GR_.pdf`: bản PDF Claude sớm hơn, 32 trang; đã mở kiểm tra đầu tệp, vẫn ghi 2 sinh viên. Tài liệu tham khảo lịch sử, **không phải bản chuẩn hiện hành**.
- `C:\Users\ADMIN\Documents\Codex\2026-10-21\https-qldt-hust-edu-vn-students\outputs\`: dữ liệu đề tài HUST và phân loại ban đầu (`hust-de-tai.json/.xlsx`, `hust-de-tai-phan-loai.json/.xlsx`, `phan-loai-va-goi-y.md`, `ghi-chu-thu-thap.md`). `phan-loai-va-goi-y.md` ghi 1.006 đề tài, 18 nhóm và đề tài #77. Chỉ cần chuyển nếu muốn truy lại nguồn chọn đề tài; không phải source của app phim. Thư mục công cụ scrape nằm trong `work\` ở workspace cũ, không thuộc dự án hiện hành.

### Liên kết nguồn

- Cổng đề tài HUST: <https://qldt.hust.edu.vn/students/project/topic> (có thể cần đăng nhập; lần này chưa mở lại).
- MovieLens: <https://grouplens.org/datasets/movielens/>; xem `data\ml-1m\README` cho mô tả gói cụ thể.
- Nguồn Kion: <https://github.com/irsafilo/KION_DATASET>; gói được ghi trong `sample_manifest.json`: <https://github.com/irsafilo/KION_DATASET/blob/main/data_en.zip>.
- Neo4j GraphAcademy: <https://graphacademy.neo4j.com/>; khóa Neo4j Fundamentals: <https://graphacademy.neo4j.com/courses/neo4j-fundamentals/>.
- Bài thực hành mô hình hóa người dùng đã báo hoàn tất: <https://graphacademy.neo4j.com/courses/neo4j-fundamentals/1-graph-thinking/4-build-data-model>.
- Bài đọc/truy vấn kế tiếp được nhắc ở ngữ cảnh trước: <https://graphacademy.neo4j.com/courses/neo4j-fundamentals/2-querying-graphs/1-reading-data>. **Cần mở lại để xác nhận lesson hiện hành và vị trí người dùng thực sự đang học.**

## 7. Mã nguồn, môi trường và kiểm tra

- **Thư mục làm việc chính xác cho dự án:** `D:\KING\IT\2026.1\Graduation Research 2`. Thư mục làm việc mặc định của cuộc chat (`C:\Users\ADMIN\Documents\Codex\2026-10-21\https-qldt-hust-edu-vn-students`) là workspace scrape cũ, **không phải** nơi triển khai app.
- `git status --short --branch` chạy tại thư mục dự án trả `fatal: not a git repository`. Do đó **không có nhánh, commit hoặc trạng thái uncommitted xác định được** ở đây. Không gán bừa hash/branch. Tệp `HANDOFF.md` mới được tạo ngoài Git.
- Chưa thấy repo ứng dụng, `requirements.txt`, `pyproject.toml`, `docker-compose.yml`, script chạy web, test suite hoặc notebook model trong dự án. Không có câu lệnh cài/chạy app để bàn giao.
- Script duy nhất có tác dụng xử lý dữ liệu tìm thấy là `data\kion-learning\prepare_sample.py`. Nó cần Python, `pandas` và `data_en.zip`; muốn tái tạo có thể chạy từ root bằng `python data\kion-learning\prepare_sample.py`. **Lượt này không chạy lại**, vì nó ghi lại CSV mẫu đang dùng; chỉ đọc script và kiểm tra các đầu ra đã có.
- Kiểm tra gần nhất trong lượt này: đọc được 4 PDF bằng PyMuPDF (`GR_.pdf` 32 trang; `do-an-tot-nghiep-tu-van.pdf` 45 trang; `build\main.pdf` 7 trang; PDF lộ trình cũ 6 trang); đếm dữ liệu MovieLens là 1.000.209/3.883/6.040 dòng; đếm CSV Kion mẫu là 2.118 phim và 6.608 tương tác; đọc được `README.md` và manifest Kion; kiểm tra PPTX mới 8 slide, deck cũ 10 slide. **Không** chạy test chức năng ứng dụng, benchmark hoặc truy vấn Neo4j trong lượt này.
- Không ghi trong tài liệu này bất kỳ mật khẩu nào. Nếu một môi trường khác cần nối vào Neo4j, chỉ cấu hình **URI/host, tên database `neo4j`, username và password do người dùng cung cấp riêng**, không nhúng vào bàn giao. Hiện chỉ biết tên instance `kion-learning`; không xác minh URI/cổng và không lưu thông tin đăng nhập.

## 8. Sở thích và quy tắc làm việc

### Người dùng đã nói trực tiếp

- Muốn học **chậm, từng bước**, không nói lan man và không đẩy quá nhiều khái niệm cùng lúc.
- Đã nắm môn cơ sở dữ liệu quan hệ/MySQL và thuật toán đồ thị cổ điển; đang mới với Neo4j/Cypher, cần giải thích trên ví dụ cụ thể.
- Không xem video GraphAcademy nữa; muốn trợ lý đọc phần **Read** rồi giảng lại.
- Dùng dữ liệu nhỏ để hiểu quy trình trước khi mở rộng; hiện chưa đụng đến model AI.
- Làm đồ án **một mình**, có khoảng 12 tháng, muốn làm nghiêm túc; sau mỗi chặng học vụ đều có sản phẩm hoàn thiện.
- Tài liệu/slide trình thầy cần rõ việc **sản phẩm làm gì** trước khi bàn sâu công nghệ; slide tối giản, nói vừa đủ.
- Không ép người dùng sản phẩm chấm sao; hệ thống ghi nhận thao tác xem trong luồng app và favorite, tương tự trải nghiệm phim thông dụng.
- Với bản Claude cũ, người dùng chỉ muốn **phản biện** rồi chờ Claude trả lời, không ra lệnh cho Claude; sau khi Claude hết quota, người dùng chuyển việc tiếp tục cho trợ lý này.
- Trong slide, dùng “Graduation Research 2”, “Graph Database”, không nhắc “giai đoạn 2”; **chỉ thay slide**.

### Suy đoán làm việc hợp lý, chưa phải chỉ thị chính thức

- Nên ưu tiên một bài tập Cypher nhỏ và kiểm tra kết quả trước khi giao bài tiếp theo; đây là cách hỗ trợ phù hợp với yêu cầu học chậm, nhưng người dùng chưa đặt quy tắc số bài mỗi lượt.
- Nên dùng `MovieLens-1M` làm benchmark đầu và Kion mẫu cho học graph; hiện phù hợp tài liệu, song chưa được giảng viên xác nhận là cấu hình đánh giá cuối.
- Nên tránh yêu cầu phát phim thật trong bản demo; tài liệu cho phép phát giả lập nhưng phạm vi cuối cùng còn cần người dùng/giảng viên xác nhận.

## 9. Điều chưa chắc chắn hoặc cần quyết định

1. **Tình trạng Neo4j hiện nay:** instance `kion-learning` còn chạy không, dữ liệu có đúng count không, kiểu dữ liệu và constraint hiện ra sao, có node bài tập khác không — chưa truy vấn lại. Không tự kết luận từ ảnh cũ.
2. **Dataset đánh giá chính thức:** MovieLens-1M, Kion đầy đủ hay dữ liệu khác? MovieLens có explicit rating; Kion có implicit watch tổng hợp. Giao thức, baseline và metric sẽ khác. Chưa có quyết định của thầy được ghi rõ trong lịch sử truy cập.
3. **Bộ phương pháp “mới nhất” và paper:** thầy yêu cầu tìm; chưa có bản tổng quan đã xác minh từ nguồn khoa học. Danh sách trong Claude cũ là tư liệu khởi đầu cần kiểm tra, không phải SOTA kết luận.
4. **Khái niệm “thời gian thực”:** cần định nghĩa đo được (ví dụ độ trễ từ hành động đến danh sách mới), phân biệt cập nhật graph/rerank với chu kỳ retrain LightGCN. Chưa có SLA hay phép đo thực tế.
5. **Tiến độ GraphAcademy:** người dùng nói xong bài thực hành; chưa biết website đã lưu tiến độ, đã hoàn thành quiz hay bài nào thực sự đang mở sau khi chuyển công cụ.
6. **Văn bản chính thức cho giảng viên:** roadmap TeX vẫn nói hai giai đoạn và bản build hiện là tài liệu làm việc; slide mới đã đổi thuật ngữ riêng. Nếu cần nộp PDF, phải xác nhận phạm vi chỉnh sửa và biên dịch đúng bản mới.
7. **Bản Claude PDF/TeX:** chưa kiểm chứng toàn bộ 30+ trích dẫn, số liệu hay tính khả thi tài nguyên; đừng viện dẫn như đã kiểm toán. Bản `GR_.pdf` chỉ được kiểm tra metadata và trang đầu trong lượt này.
8. **Mã nguồn và version control:** hiện chưa có Git repo cho app. Người dùng chưa yêu cầu tạo repo trong lượt bàn giao; đừng tự khai đã có codebase.

## 10. Bước tiếp theo theo thứ tự ưu tiên

1. **Xác lập điểm học đang đứng.** Mở đúng bài *Neo4j Fundamentals → Reading Graphs* và phần Read hiện hành; nối với câu hỏi `MATCH` vừa học. **Đạt khi:** người dùng giải thích được `MATCH (u:User)-[:WATCHED]->(m:Movie)` tìm mẫu quan hệ nào và viết/đọc được một truy vấn đơn giản, không cần học model.
2. **Kiểm tra database Kion bằng truy vấn chỉ đọc.** Trên đúng instance `kion-learning`, kiểm tra count node/relationship, nhãn, tên property, kiểu `last_watch_dt`, constraint/index; ghi kết quả. **Đạt khi:** có kết quả truy vấn hiện thời và so với mốc 500/2.118/6.608, chênh lệch nào cũng được giải thích; không nhập lại CSV, không xóa dữ liệu.
3. **Thực hành truy vấn gợi ý qua quan hệ ở quy mô nhỏ.** Cùng người dùng thử 2–3 truy vấn Cypher: phim một người đã xem, người cùng xem một phim, phim ứng viên qua người có giao nhau; chỉ giải thích là **ứng viên**, không cam kết họ sẽ thích. **Đạt khi:** truy vấn chạy trên Kion, kết quả có thể chỉ ra các đường nối thật và lọc phim user đã xem.
4. **Chốt tài liệu đầu vào cho bước đánh giá sau này.** Đối chiếu MovieLens rating và Kion watch, ghi rõ mỗi bộ trả lời câu hỏi nào; hỏi người dùng/giảng viên khi họ sẵn sàng về dữ liệu đánh giá chính và phạm vi demo. **Đạt khi:** có một quyết định ghi bằng văn bản về dataset, tín hiệu mục tiêu, train/test theo thời gian hay cách khác, baseline đầu; chưa cần train model lúc người dùng chưa muốn.
5. **Sau khi người dùng chủ động sang phần nghiên cứu:** khảo sát paper và cách đánh giá bằng nguồn gốc, dựng baseline có thể tái lập, rồi mới cân nhắc LightGCN. **Đạt khi:** mọi so sánh dùng cùng dữ liệu/split/metric, kết quả có mã chạy và không tuyên bố embeddings cập nhật tức thì nếu chưa có cơ chế.

## Bộ tệp nên chuyển kèm

**Tối thiểu để tiếp quản:** `HANDOFF.md`; `roadmap-giai-doan-1\main.tex`; `roadmap-giai-doan-1\build\main.pdf`; `roadmap-giai-doan-1\presentation\de-xuat-graduation-research-2.pptx`; toàn bộ `data\kion-learning\README.md`, `prepare_sample.py`, `sample_manifest.json`, `sample_films.csv`, `sample_interactions.csv`; `data\ml-1m\README`, `ratings.dat`, `movies.dat`, `users.dat`.

**Nếu cần tái tạo dữ liệu hoặc nghiên cứu sâu hơn:** `data\kion-learning\data_en.zip`; `data\kion-learning\items_en.csv`; `data\ml-1m.zip` và `.md5`; `do-an-tot-nghiep-tu-van.tex` (đính kèm cảnh báo đây là bản cũ); có thể thêm PDF Claude và bộ HUST `outputs` nếu cần truy lịch sử. `incomplete-do-not-use` và các bản slide/PDF cũ không cần chuyển cho luồng làm việc chính.

Không đưa mật khẩu, khóa API, cookie hay phiên đăng nhập vào gói chuyển. Những thông tin này không có trong tài liệu bàn giao.

## Bổ sung ngày 29/10/2026 — khảo sát theo hai nhận xét còn lại của thầy

Tệp mới `khao-sat-phuong-phap-va-danh-gia.md` đã được tạo trong thư mục gốc dự án. Tệp này tổng hợp có nguồn một số hướng gợi ý từ baseline đến các bài RecSys 2025–2026, phân biệt MovieLens-1M (rating) và Kion (lượt xem), đồng thời đề xuất giao thức đánh giá theo thời gian, cùng tập ứng viên và metric. Đây là **khảo sát và thiết kế sơ bộ**, chưa có thực nghiệm, mã model hoặc số đo của đồ án. Nếu chuyển công việc sau ngày này, hãy chuyển thêm tệp khảo sát và đọc nó trước khi trả lời về phương pháp/đánh giá.

## Bổ sung ngày 12/11/2026 — prototype và báo cáo tiến độ

Người dùng cần báo cáo gấp theo yêu cầu thầy về mức hoàn thành tối thiểu 40%. Đã tạo thư mục `prototype-kion` gồm mã đánh giá, mã nạp/truy vấn Neo4j, giao diện Streamlit đọc CSV và giao diện Streamlit dùng Neo4j, hướng dẫn chạy `README.md`, tóm tắt `BAO_CAO_TIEN_DO.md`, slide 8 trang trong `outputs/bao-cao-tien-do-2026-11-12.pptx`. Có script `run_demo.ps1` hỏi mật khẩu Neo4j trên máy và chạy check/import/app; không lưu mật khẩu trong dự án.

`evaluate.py` **đã chạy thật** trên Kion đầy đủ, chỉ giữ phim. Split theo `last_watch_dt`: train đến 04/08/2021, validation 05–14/08, test từ 15/08. Trên 3.000 user test và 11.531 phim ứng viên từ train, phim phổ biến đạt Recall@10 0,09325 / NDCG@10 0,07067; phương pháp quan hệ thể loại + độ phổ biến đạt 0,10036 / 0,07425. Kết quả đầy đủ và tham số ở `results/evaluation.json`. Đây là thí nghiệm sơ bộ; Kion chỉ có ngày xem **gần nhất** cho mỗi cặp user–phim, nên một cặp ở test có thể từng được xem trước train mà dữ liệu không cho thấy. Không tuyên bố đây là dự đoán chính xác lượt xem phim đầu tiên.

Đã kiểm tra cú pháp Python (`compileall`), hàm gợi ý CSV với user mới và user 705, phép chấm điểm graph bằng dữ liệu giả, Streamlit CSV khởi động và trả health 200. PPTX đã qua kiểm tra cấu trúc, bố cục và xem PNG cả 8 slide. **Chưa chạy truy vấn/ứng dụng với Neo4j thật trong lượt này**, vì instance không chạy khi kiểm tra và người dùng muốn tự chạy mã thay vì điều khiển UI. Người dùng cần bật `kion-learning` rồi làm theo `prototype-kion/README.md`; bước `check` và `import` sẽ xác nhận graph hiện tại. Không khẳng định đã đạt 40% toàn đồ án vì chưa có rubric của thầy, app và model nghiên cứu chưa hoàn chỉnh.
