# Báo cáo quá trình Graduation Research 2

**Đề tài Hệ gợi ý phim ứng dụng Graph Database**  
Ngày 25/11/2026

## 1. Giới thiệu dự án và kết quả đã thực hiện

Đồ án xây dựng một ứng dụng chọn ra những phim mà mỗi người có khả năng muốn xem. Với một kho phim chung, người mới có thể chọn thể loại yêu thích để nhận gợi ý đầu tiên. Khi có lịch sử, hệ thống dùng những phim họ đã tương tác để tính lại thứ tự. Người dùng có thể nhận gợi ý ngay cả khi họ chỉ xem phim và ít khi để lại đánh giá.

Đến nay, đồ án đã làm được : 

- Chuẩn bị hơn **4,1 triệu bản ghi tương tác phim** từ Kion cho thực nghiệm và đưa một mẫu nhỏ vào Neo4j để chạy ứng dụng.
- Xây dựng các cách gợi ý theo độ phổ biến, theo thể loại và theo hành vi đồng xem. Huấn luyện thêm LightGCN để so sánh với các cách này.
- Đánh giá trên dữ liệu chia theo thời gian. Kết quả là cơ sở để dùng cách gợi ý khác nhau tùy số phim trong lịch sử của người dùng.
- Tích hợp bộ gợi ý vào ứng dụng demo. Ứng dụng lưu được thể loại đã chọn, thao tác mở phim và Yêu thích. Danh sách thay đổi sau tương tác và lịch sử vẫn còn khi mở lại hồ sơ.

## 2. Kỹ thuật đã sử dụng và cách áp dụng

### 2.1. Neo4j và Cypher

**Neo4j** là hệ quản trị cơ sở dữ liệu đồ thị (Graph Database) thuộc nhóm **NoSQL**. Đồ án dùng Neo4j để lưu người dùng và phim dưới dạng nút, còn các lượt xem và thao tác Yêu thích được lưu dưới dạng quan hệ nối các nút đó. [Tài liệu Neo4j về cơ sở dữ liệu đồ thị và NoSQL](https://neo4j.com/docs/getting-started/appendix/graphdb-concepts/graphdb-vs-nosql/)

**Cypher** là ngôn ngữ truy vấn của Neo4j. Ứng dụng dùng Cypher để tìm phim theo mã, đọc lịch sử của một hồ sơ và ghi quan hệ mới khi người dùng tương tác. [Tài liệu truy vấn Cypher](https://neo4j.com/docs/getting-started/cypher/)

### 2.2. Bốn phương pháp gợi ý

#### a. Độ phổ biến tạo danh sách khởi đầu

Đây là cách xếp phim theo số người đã xem. Hệ thống đếm số người khác nhau có bản ghi xem mỗi phim trong Kion, rồi xếp phim có nhiều người xem lên trước. Khi người dùng bỏ qua bước chọn thể loại, ứng dụng dùng thứ tự này trên toàn kho demo. Độ phổ biến cũng là mốc so sánh để xem việc cá nhân hóa cải thiện kết quả đến đâu.

#### b. Gợi ý theo thể loại tìm phim hợp với nội dung người dùng quan tâm

Đây là phương pháp dựa trên nội dung phim. Hệ thống đọc các nhãn như hài, phiêu lưu hoặc trinh thám, rồi tính điểm cho từng thể loại dựa trên các phim trong lịch sử. Chẳng hạn, với dữ liệu Kion, phim được xem 90% đóng góp nhiều hơn phim được xem 10%. Khi hồ sơ có 1–2 phim khác nhau, hệ thống kết hợp mức độ trùng thể loại với độ phổ biến để xếp hạng.

#### c. ItemKNN tìm phim thường được xem cùng

Đây là phương pháp lọc cộng tác, tức dùng hành vi của nhiều người để gợi ý cho một người. Từ dữ liệu huấn luyện, hệ thống đếm số người đã xem cả hai phim rồi điều chỉnh theo số người xem từng phim. Mỗi phim được lưu kèm tối đa 120 phim có điểm tương đồng cao. Khi hồ sơ có từ 3 phim khác nhau, ứng dụng tra bảng này. Nếu một ứng viên tương đồng với nhiều phim trong lịch sử, điểm từ các phim đó được cộng lại. [Sarwar và cộng sự, 2001, về lọc cộng tác dựa trên độ tương đồng giữa các mục](https://doi.org/10.1145/371920.372071)

#### d. LightGCN học cách xếp hạng từ các liên kết xem

LightGCN là mô hình học sâu trên đồ thị người dùng–phim. Đồ án dựng đồ thị huấn luyện từ các bản ghi Kion. Mô hình biểu diễn mỗi người và mỗi phim bằng một dãy số, rồi thu thập thông tin từ các nút lân cận qua hai bước trên đồ thị. Khi huấn luyện bằng PyTorch, mô hình học cách chấm điểm phim đã xem cao hơn phim chưa có bản ghi xem. Sau huấn luyện, đồ án dùng các điểm đó để xếp hạng và so sánh với ItemKNN cùng các phương pháp còn lại. [Bài báo LightGCN](https://arxiv.org/abs/2002.02126)

Phần khảo sát phương pháp mới cũng tìm hiểu *Beyond Immediate Click* (RecSys 2025), một nghiên cứu về gợi ý phim theo chuỗi hành vi có xét mức độ xem. [Bài báo Beyond Immediate Click](https://doi.org/10.1145/3705328.3748076)

## 3. Dữ liệu dùng để xây dựng và mô phỏng hệ thống

Đồ án đã tìm hiểu MovieLens-1M, bộ dữ liệu lưu điểm đánh giá phim. **Kion là bộ dữ liệu chính** vì có hành vi xem từ một dịch vụ phát video, gồm ngày xem, thời lượng và tỷ lệ đã xem. Những thông tin đó phù hợp với câu hỏi của đồ án về việc gợi ý từ lịch sử xem. [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) · [Nguồn dữ liệu Kion](https://github.com/irsafilo/KION_DATASET)

| Thành phần | Nội dung dùng trong hệ thống |
|---|---|
| **Danh mục phim** | `item_id` là mã phim. Các cột tên phim, năm phát hành và thể loại cung cấp thông tin hiển thị và dữ liệu cho cách gợi ý theo thể loại. |
| **Hồ sơ người dùng** | `user_id` là mã người dùng. App dùng mã này để lấy lịch sử đúng hồ sơ. |
| **Bản ghi tương tác** | `user_id` và `item_id` nối một người với một phim. `last_watch_dt` ghi ngày xem gần nhất, `total_dur` ghi tổng thời lượng xem và `watched_pct` ghi tỷ lệ phim đã xem. |

**Ví dụ từ dữ liệu mẫu.** Mã phim `5732` xuất hiện trong cả danh mục và bản ghi xem ở Hình 1. Nhờ mã này, Neo4j có thể nối người dùng `705` với phim *The Secret Attraction* và lưu ngày xem cùng tỷ lệ đã xem trên quan hệ giữa hai nút.

![Hai bản ghi Kion có chung mã phim 5732](report-evidence/mau-du-lieu-kion.png)

*Hình 1. Một dòng từ danh mục phim và một dòng từ mẫu tương tác Kion. Mã phim chung nối hai bản ghi.*

- **Quy mô thực nghiệm.** Phần Kion đã lọc theo nội dung loại phim có **4.137.134 bản ghi tương tác, 759.559 người dùng và 11.813 phim** trong toàn kỳ.
- **Quy mô demo.** Lấy ngẫu nhiên **500 người dùng** trong nhóm có ít nhất 5 bản ghi phim, dùng seed 42 để chọn lại được cùng mẫu. Giữ các bản ghi phim của họ, thu được **2.118 phim và 6.608 bản ghi xem** để đưa vào Neo4j. Khi chạy demo, ứng dụng ghi thêm thể loại khởi đầu, lượt mở phim mô phỏng và Yêu thích vào hồ sơ. Tỷ lệ xem dùng trong thực nghiệm đến từ bản ghi Kion.

## 4. Quy trình gợi ý từ hồ sơ mới đến khi có lịch sử

### 4.1. Hồ sơ mới nhận danh sách đầu tiên

Trong demo, người dùng bắt đầu bằng một mã hồ sơ. Nếu hồ sơ chưa có lịch sử và chưa hoàn thành bước khởi đầu, ứng dụng cho chọn tối đa ba thể loại có trong kho phim.

- **Nếu chọn thể loại**, ứng dụng giữ các phim thuộc ít nhất một thể loại đã chọn và xếp các phim đó theo độ phổ biến. Ví dụ, người dùng chọn Hoạt hình, Phiêu lưu và Hài thì một phim có nhãn Phiêu lưu đã đủ điều kiện xuất hiện. Danh sách có tối đa 10 phim. Nếu kho chỉ có ít phim phù hợp, ứng dụng hiển thị số phim tìm được.
- **Nếu bấm Bỏ qua**, ứng dụng xếp theo độ phổ biến trong toàn bộ kho demo.

Neo4j lưu cả thể loại đã chọn và quyết định bỏ qua để lần mở lại hồ sơ có thể hiển thị danh sách ngay.

### 4.2. Tương tác đầu tiên tạo lịch sử cho hồ sơ

Khi người dùng bấm **Xem phim** hoặc **Yêu thích**, ứng dụng lưu phim và loại thao tác vào Neo4j. Trong demo, nút Xem phim mô phỏng lượt mở phim. Tỷ lệ phim đã xem của các hồ sơ Kion đến từ dữ liệu gốc.

Với **1–2 phim khác nhau** trong lịch sử, ứng dụng quay lại xét toàn bộ kho phim. Hệ thống tính mức độ phù hợp dựa trên thể loại của các phim đã tương tác, trong đó thao tác **Yêu thích** được tính mạnh hơn một lượt mở. Ví dụ, thêm một phim hành động vào Yêu thích giúp các phim hành động khác có thêm điểm thể loại. Ứng dụng kết hợp điểm đó với độ phổ biến, lọc các phim đã tương tác và hiển thị danh sách mới.

### 4.3. Từ ba phim khác nhau, ItemKNN khai thác hành vi đồng xem

Ứng dụng lấy các phim trong lịch sử làm điểm xuất phát và tra bảng tương đồng ItemKNN. Ví dụ, nếu phim D thường được xem cùng phim A và phim B trong lịch sử, D có thể nhận điểm từ cả A lẫn B. Sau khi cộng điểm, ứng dụng loại các phim đã tương tác và xếp các phim còn lại. Nếu số phim có điểm tương đồng còn ít, hệ thống bổ sung phim phổ biến vào các vị trí còn trống.

Hệ thống đếm **số phim khác nhau**. Nếu người dùng mở rồi thêm cùng một phim vào Yêu thích, hệ thống vẫn tính phim đó một lần. Mốc ba phim là điểm chuyển sang ItemKNN dựa trên kết quả ở mục 5. Khi người dùng mở lại ứng dụng, Neo4j cung cấp lựa chọn ban đầu hoặc lịch sử đã lưu để ứng dụng tính danh sách tương ứng.

**Vai trò của LightGCN.** Đồ án đã huấn luyện mô hình học sâu này trên Kion và dùng nó để tạo danh sách gợi ý trong thí nghiệm. Bản demo dùng ItemKNN ở mốc từ ba phim vì phương pháp này đạt điểm cao hơn LightGCN trên cùng nhóm người dùng. Kết quả được trình bày ở mục 5.

## 5. Đánh giá kết quả dự đoán

### 5.1. Cho hệ thống biết lịch sử cũ, rồi kiểm tra bằng dữ liệu về sau

Ví dụ, ta chỉ cho hệ thống biết Mai từng xem gì đến đầu tháng 8 và yêu cầu gợi ý 10 phim. Sau khi có danh sách, ta mở dữ liệu về sau để xem Mai thực sự có bản ghi xem những phim nào. Trong bài thử này, một gợi ý được tính là đúng khi phim đó xuất hiện trong phần dữ liệu dùng để kiểm tra.

Đồ án thực hiện bài thử này trên Kion theo ba khoảng thời gian trong năm 2021.

| Khoảng thời gian | Vai trò |
|---|---|
| Đến hết **04/08** | Dùng lịch sử xem để huấn luyện các phương pháp và lập kho **11.531 phim** đã xuất hiện trong tập huấn luyện. |
| **05–14/08** | Thử và chọn cấu hình, chẳng hạn trọng số của điểm thể loại hoặc số phim tương đồng dùng trong ItemKNN. |
| **15–22/08** | Giữ cấu hình đã chọn và chấm điểm trên các bản ghi xem ở khoảng thời gian này. |

Với mỗi người, các phương pháp xếp hạng cùng một kho phim và loại các phim đã có trong lịch sử huấn luyện của người đó. Phần dùng để chấm gồm những phim người đó có bản ghi xem trong kỳ kiểm tra và thuộc kho ứng viên. Mỗi người được đưa vào phép chấm có ít nhất một phim như vậy.

### 5.2. Chấm một danh sách gợi ý

Giả sử Mai có **4 phim** trong phần dữ liệu dùng để chấm. Danh sách A tìm đúng 2 phim ở hạng **1 và 3**. Danh sách B cũng tìm đúng 2 phim nhưng ở hạng **7 và 10**. Hai câu hỏi dưới đây cho thấy vì sao cần cả hai chỉ số.

**Recall@10 đo danh sách tìm lại được bao nhiêu phim.** Gọi $H$ là số phim đúng trong 10 gợi ý đầu và $M$ là tổng số phim của người dùng trong phần dữ liệu dùng để chấm. Công thức là $\mathrm{Recall}@10=H/M$. Cả A và B đều có Recall@10 bằng **2/4 = 0,50**. [Manning, Raghavan và Schütze, *Introduction to Information Retrieval*, mục 8.3](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf)

**NDCG@10 đo phim đúng được xếp cao đến đâu.** Một phim đúng ở hạng $r$ đóng góp $1/\log_2(r+1)$ điểm. Phim ở hạng 1 đóng góp 1 điểm, phim ở hạng 3 đóng góp 0,5 điểm. Cộng các điểm trong 10 vị trí đầu được **DCG@10**. Sau đó chia cho **IDCG@10**, tức số điểm nếu xếp các phim đúng lên những vị trí đầu tiên. Bước này đưa kết quả về thang từ 0 đến 1. [Järvelin và Kekäläinen, 2002, về điểm xếp hạng chuẩn hóa](https://doi.org/10.1145/582415.582418) · [Wang và cộng sự, 2013, về công thức giảm điểm theo vị trí](https://proceedings.mlr.press/v30/Wang13.pdf)

$$
\mathrm{DCG}@10=\sum_{r=1}^{10}\frac{y_r}{\log_2(r+1)}
\qquad
\mathrm{NDCG}@10=\frac{\mathrm{DCG}@10}{\mathrm{IDCG}@10}
$$

Trong công thức, $y_r$ bằng 1 nếu phim ở hạng $r$ là phim đúng và bằng 0 với các vị trí còn lại. Với Mai, điểm lý tưởng là **2,562**, tính bằng cách đặt cả 4 phim đúng vào hạng 1 đến 4. Chia điểm thực tế cho cùng mức lý tưởng này cho kết quả sau.

| Danh sách | Hạng của hai phim đúng | Recall@10 | Điểm DCG@10 | NDCG@10 |
|---|---|---:|---:|---:|
| A | 1 và 3 | 0,50 | 1,500 | 0,586 |
| B | 7 và 10 | 0,50 | 0,622 | 0,243 |

Hai danh sách tìm đúng số phim như nhau. NDCG@10 chấm A cao hơn vì Mai thấy các phim đúng sớm hơn khi đọc từ đầu danh sách.

### 5.3. Từ điểm của từng người đến kết quả thực nghiệm

Hệ thống tính Recall@10 và NDCG@10 riêng cho từng người rồi lấy trung bình trong nhóm. Ví dụ, Recall@10 **0,11837** của ItemKNN là trung bình của các tỷ lệ tìm lại phim trên **3.000 người** có từ ba phim trong lịch sử huấn luyện. Bốn phương pháp dưới đây được chấm trên cùng 3.000 người và cùng kho phim.

| Phương pháp | Recall@10 | NDCG@10 |
|---|---:|---:|
| Độ phổ biến | 0,09325 | 0,07067 |
| Thể loại và độ phổ biến, có xét tỷ lệ xem | 0,09691 | 0,07460 |
| LightGCN | 0,10724 | 0,08126 |
| **ItemKNN** | **0,11837** | **0,08673** |

### 5.4. Kết quả dẫn đến lựa chọn nào trong ứng dụng?

**ItemKNN đạt kết quả cao hơn LightGCN trong phép thử này.** Trên cùng 3.000 người có từ ba phim trong lịch sử, ItemKNN đạt điểm cao hơn ở cả Recall@10 và NDCG@10. NDCG@10 là **0,08673** với ItemKNN và **0,08126** với LightGCN, chênh khoảng **0,00548 điểm**.

Với nhóm **1–2 phim**, cách theo thể loại đạt NDCG@10 **0,12726**, cao hơn ItemKNN **0,10241**. Đồ án chọn quy tắc theo kết quả ở tập chọn cấu hình và dùng tập kiểm tra để đo lại. Quy tắc đưa vào ứng dụng là dùng thể loại khi lịch sử còn ngắn và chuyển sang ItemKNN từ phim thứ ba.

Trên mẫu kiểm tra **9.000 người**, mỗi nhóm lịch sử có 3.000 người, quy tắc này đạt NDCG@10 **0,12425**. Dùng độ phổ biến cho cả ba nhóm đạt **0,11781**. Mức tăng tương đối là khoảng **5,47%**, tính bằng cách lấy chênh lệch $(0{,}12425-0{,}11781)$ chia cho mốc so sánh $0{,}11781$.

![So sánh NDCG@10 trên hai mẫu kiểm tra Kion](report-evidence/ket-qua-ndcg-kion.png)

*Hình 2. NDCG@10 từ các lần chạy thực nghiệm. Bên trái so sánh bốn cách trên cùng nhóm 3.000 người. Bên phải so sánh quy tắc chọn theo lịch sử với độ phổ biến trên mẫu 9.000 người chia đều ba nhóm.*

Kion lưu **ngày xem gần nhất** theo cặp người dùng và phim. Vì vậy, kết quả phản ánh khả năng xếp hạng phim có bản ghi xem ở kỳ sau. Bước chọn thể loại của hồ sơ mới được kiểm tra qua luồng demo ở mục 6. [Mô tả bộ dữ liệu Kion](https://github.com/irsafilo/KION_DATASET)

## 6. Demo một hồ sơ từ đầu đến cuối

Luồng dưới đây được kiểm thử qua giao diện Streamlit trên một Neo4j tạm, với mẫu Kion 2.118 phim và bảng tương đồng ItemKNN đã tạo. Hồ sơ `20000001` bắt đầu với lịch sử trống.

| Bước | Thao tác | Kết quả quan sát được |
|---|---|---|
| **0 phim** | Chọn Hoạt hình, Phiêu lưu và Hài. | Cả 10 phim gợi ý đều khớp ít nhất một lựa chọn. *Devyataev* đứng đầu và khớp thể loại Phiêu lưu. |
| **1 phim** | Bấm Xem phim đối với *Devyataev*. | Neo4j lưu lượt mở. App loại phim vừa mở và cập nhật danh sách theo lịch sử. *The Wrath of Man* lên đầu. |
| **2 phim** | Thêm *The Wrath of Man* vào Yêu thích. | App vẫn xếp hạng theo thể loại. *Eight Hundred* đứng hạng 6. |
| **3 phim** | Bấm Xem phim đối với *The Great-Grandmother of Easy Behavior*. | App chuyển sang ItemKNN. *Eight Hundred* lên hạng 1 với lý do gợi ý là tương đồng với *The Wrath of Man*, phim hồ sơ vừa thêm vào Yêu thích. |
| **Mở phiên mới** | Mở lại cùng mã hồ sơ. | Neo4j giữ lịch sử và ứng dụng trả lại cùng thứ tự top 10 ở mốc ba phim. |

![Hồ sơ 20000001 chọn Hoạt hình, Phiêu lưu và Hài](report-evidence/demo-01-chon-the-loai.png)

*Hình 3a. Hồ sơ mới chọn ba thể loại trên ứng dụng.*

![Devyataev đứng đầu danh sách vì khớp thể loại Phiêu lưu](report-evidence/demo-02-goi-y-ban-dau.png)

*Hình 3b. Danh sách đầu tiên ghi rõ thể loại đã chọn làm lý do gợi ý.*

![Eight Hundred đứng hạng 6 sau hai phim tương tác](report-evidence/demo-truoc-itemknn.png)

*Hình 4a. Sau hai phim tương tác, Eight Hundred ở hạng 6.*

![Eight Hundred lên hạng 1 sau tương tác với phim thứ ba](report-evidence/demo-03-sau-ba-phim.png)

*Hình 4b. Từ phim thứ ba, ItemKNN đưa Eight Hundred lên hạng 1 nhờ tín hiệu đồng xem với The Wrath of Man.*

Một ca kiểm tra riêng xác nhận rằng bấm **Bỏ qua** cho đúng top 10 phim phổ biến và lần mở sau vẫn nhớ lựa chọn đó. Luồng cập nhật theo lịch sử ở phiên bản trước đã chạy trên `kion-learning`. Bước chọn thể loại mới được xác nhận trên Neo4j tạm và còn chờ chạy lại trên `kion-learning`.

## 7. Dự định trong tương lai

1. **Tìm hiểu vì sao LightGCN đạt điểm thấp hơn ItemKNN trong phép thử hiện tại.** Giữ nguyên dữ liệu và cách đánh giá trên Kion, thử các cấu hình LightGCN khác về số lớp và số chiều biểu diễn. So sánh kết quả theo độ dài lịch sử để xem chênh lệch xuất hiện ở những nhóm người dùng nào.
2. **Phát triển bản demo thành ứng dụng hoàn chỉnh.** Hoàn thiện luồng tạo hồ sơ và chọn thể loại, thêm tìm kiếm và trang chi tiết phim, đồng thời cho người dùng xem lại lịch sử và quản lý danh sách Yêu thích. Kiểm tra một người có thể cài đặt ứng dụng trên máy khác và đi hết luồng từ tạo hồ sơ đến nhận danh sách đã cập nhật.
3. **Thử thêm các phương pháp gợi ý.** Khảo sát **EASE**, một mô hình tuyến tính học mối liên hệ giữa các phim từ lịch sử tương tác, và **SASRec**, một mô hình dùng thứ tự các phim đã tương tác để dự đoán phim tiếp theo. Đánh giá các phương pháp trên cùng các mốc thời gian và kho phim với ItemKNN để xem cách nào cải thiện kết quả. [Steck, 2019, về EASE](https://arxiv.org/abs/1905.03375) · [Kang và McAuley, 2018, về SASRec](https://arxiv.org/abs/1808.09781)
