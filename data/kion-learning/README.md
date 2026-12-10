# Mẫu dữ liệu Kion để học Graph Database

Nguồn: [KION_DATASET của nhóm tác giả](https://github.com/irsafilo/KION_DATASET). Đây là dữ liệu ẩn danh từ dịch vụ xem phim/chương trình truyền hình Kion. Gói `data_en.zip` đã được kiểm tra: 5.476.251 dòng tương tác, 962.179 người dùng, 15.706 nội dung. SHA-256 của gói đã tải: `FDDC5B2215BFFF49BCFA21E464441F1FC6DC30F8F4AFE41D3F23BF3FC45F3542`.

## Bắt đầu với mẫu nhỏ

- `sample_interactions.csv`: 6.608 quan hệ xem phim của 500 người dùng.
- `sample_films.csv`: thông tin của 2.118 phim tương ứng; 1.043 phim được ít nhất hai người trong mẫu cùng xem.
- `sample_manifest.json`: số liệu kiểm tra mẫu.
- `prepare_sample.py`: cách tạo lại đúng mẫu này từ `data_en.zip`.
- `items_en.csv`: bản thông tin phim tải riêng, trùng nội dung tương ứng trong gói đầy đủ.

Thư mục `incomplete-do-not-use` chứa hai lượt tải chưa đầy đủ để lưu dấu việc kiểm tra nguồn. Không sử dụng các file trong thư mục này.

Mẫu chỉ giữ nội dung loại `film`. Ta chọn ngẫu nhiên 500 người trong số những người có ít nhất 5 tương tác với phim (seed 42), rồi giữ toàn bộ các tương tác phim của họ. Cách chọn này nhằm tạo đủ đường nối chung để học truy vấn; **mẫu không đại diện cho toàn bộ người dùng Kion và không dùng làm kết quả đánh giá nghiên cứu**.

## Ý nghĩa các cột chính

- `user_id`: mã người dùng ẩn danh.
- `item_id`: mã phim; nối hai file bằng cột này.
- `last_watch_dt`: ngày xem gần nhất được ghi cho cặp người dùng–phim.
- `total_dur`: tổng thời lượng xem, đơn vị giây.
- `watched_pct`: tỷ lệ xem được ghi trong bộ dữ liệu; có thể thiếu ở một số dòng.
- `title`, `genres`, `release_year`: tên, thể loại, năm phát hành của phim. Phần thông tin phim trong gói này đã được dịch sang tiếng Anh.

Bước học đầu tiên có thể lưu mỗi người dùng và phim thành một nút, mỗi dòng trong `sample_interactions.csv` thành quan hệ `WATCHED` mang ngày và thời lượng xem. Sau đó thử tìm hai người cùng xem một phim và những phim khác một người đã xem mà người kia chưa xem.

Lưu ý: file tương tác là dữ liệu đã tổng hợp theo cặp người dùng–phim, **không phải nhật ký từng lần bấm nút phát**. Bộ này cũng không có sự kiện thêm vào Yêu thích. Không suy ra “thích” chỉ từ một lượt xem, và không coi phim chưa xem là phim bị ghét.
