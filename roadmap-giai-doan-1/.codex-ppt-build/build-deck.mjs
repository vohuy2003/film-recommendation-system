import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const root = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const build = path.join(root, '.codex-ppt-build');
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const C = { navy: '#17324F', blue: '#256487', ink: '#1F2933', muted: '#52616F', white: '#FFFFFF' };

function text(slide, value, left, top, width, height, size, opts = {}) {
  const shape = slide.shapes.add({
    geometry: 'textbox',
    position: { left, top, width, height },
    fill: 'none',
    line: { style: 'solid', fill: 'none', width: 0 },
  });
  shape.text = value;
  shape.text.style = {
    typeface: 'Arial', fontSize: size, color: opts.color ?? C.ink,
    bold: opts.bold ?? false, alignment: opts.align ?? 'left',
    verticalAlignment: 'top', wrap: 'square', autoFit: 'shrinkText',
    insets: 0,
  };
  return shape;
}

function slide(title, notes) {
  const s = deck.slides.add();
  s.background.fill = C.white;
  text(s, title, 82, 54, 1116, 84, 38, { bold: true, color: C.navy });
  s.speakerNotes.text = notes;
  return s;
}

function row(s, y, number, body, opts = {}) {
  text(s, number, 90, y, 92, 72, 31, { bold: true, color: C.blue });
  text(s, body, 194, y, 994, opts.height ?? 92, opts.size ?? 27, { color: C.ink });
}

// 1. Title
{
  const s = deck.slides.add();
  s.background.fill = C.white;
  text(s, 'Hệ khuyến nghị phim\ndựa trên cơ sở dữ liệu đồ thị', 88, 190, 1090, 175, 54, { bold: true, color: C.navy });
  text(s, 'Đề xuất đồ án tốt nghiệp', 90, 419, 1000, 48, 29, { color: C.blue });
  text(s, 'Giai đoạn 1: học, tái hiện và hoàn thiện sản phẩm', 90, 478, 1050, 48, 25, { color: C.muted });
  s.speakerNotes.text = 'Em đề xuất xây một hệ gợi ý phim lấy cơ sở dữ liệu đồ thị làm trung tâm. Buổi này em tập trung trình bày sản phẩm của giai đoạn 1 và cách em định thực hiện.';
}

// 2. Goal
{
  const s = slide('Mục tiêu của giai đoạn 1', 'Giai đoạn 1 là giai đoạn học và tái hiện. Em muốn kết thúc giai đoạn này bằng một ứng dụng chạy được, có thể kiểm tra và giải thích kết quả, trước khi chọn câu hỏi nghiên cứu ở giai đoạn 2.');
  row(s, 194, '01', 'Xây ứng dụng gợi ý phim có thể chạy và demo.');
  row(s, 330, '02', 'Dùng MovieLens-1M để học và so sánh các cách gợi ý.');
  row(s, 466, '03', 'Tạo nền tảng để nghiên cứu sâu hơn ở giai đoạn 2.');
}

// 3. User journey
{
  const s = slide('Trải nghiệm chính của người dùng', 'Người dùng mới vẫn có danh sách khởi đầu dựa trên đánh giá của cộng đồng. Khi họ bấm Xem phim hoặc thêm Yêu thích, hệ thống lưu tín hiệu và cập nhật danh sách. Giai đoạn 1 dùng màn xem mô phỏng, chưa phát phim đầy đủ.');
  row(s, 189, '01', 'Hồ sơ mới nhận gợi ý khởi đầu từ cộng đồng.');
  row(s, 324, '02', 'Người dùng tìm phim, bấm Xem phim hoặc thêm Yêu thích.');
  row(s, 459, '03', 'Danh sách gợi ý thay đổi theo lịch sử riêng của họ.');
}

// 4. Graph database
{
  const s = slide('Dữ liệu được lưu thành một đồ thị', 'Đồ thị gồm các đối tượng và quan hệ. MovieLens cung cấp người dùng, phim, thể loại và lượt đánh giá. Ứng dụng bổ sung lượt bấm Xem phim và Yêu thích. Neo4j lưu mạng liên hệ; thuật toán mới quyết định thứ tự gợi ý. Nguồn tham khảo: https://neo4j.com/docs/getting-started/data-modeling/tutorial-data-modeling/');
  text(s, 'Đối tượng', 90, 184, 420, 50, 27, { bold: true, color: C.blue });
  text(s, 'Người dùng\nPhim\nThể loại', 90, 254, 420, 234, 31, { color: C.ink });
  text(s, 'Mối quan hệ', 628, 184, 500, 50, 27, { bold: true, color: C.blue });
  text(s, 'Đánh giá bằng sao\nBấm Xem phim\nThêm vào Yêu thích\nThuộc thể loại', 628, 254, 520, 270, 31, { color: C.ink });
  text(s, 'Một người có thể tạo nhiều loại quan hệ với cùng một phim.', 90, 588, 1080, 60, 24, { color: C.muted });
}

// 5. Recommendation example
{
  const s = slide('Ví dụ: đồ thị giúp tìm phim phù hợp', 'Đây là ví dụ giả định để giải thích nguyên lý. Mai thích phim A; những người đánh giá cao A cũng đánh giá cao B, nên B là một ứng viên. Hệ thống còn phải xếp hạng và loại các phim Mai đã bấm xem.');
  row(s, 181, '01', 'Mai đưa phim A vào Yêu thích.');
  row(s, 303, '02', 'Những người đánh giá cao A cũng đánh giá cao phim B.');
  row(s, 425, '03', 'B trở thành ứng viên; hệ thống xếp hạng và kiểm tra lịch sử của Mai.', { height: 105, size: 26 });
  text(s, 'Đồ thị tìm mối liên hệ. Thuật toán chọn thứ tự gợi ý.', 90, 587, 1080, 58, 24, { color: C.blue });
}

// 6. Data
{
  const s = slide('Nguồn dữ liệu: MovieLens-1M', 'MovieLens-1M có 1.000.209 lượt đánh giá của 6.040 người dùng đối với 3.883 bản ghi phim. Bộ này không có lượt bấm Xem phim, danh sách Yêu thích hay nội dung video. Ứng dụng sẽ tự ghi nhận các hành vi mới. Nguồn: https://files.grouplens.org/datasets/movielens/ml-1m-README.txt');
  text(s, '1.000.209', 88, 201, 350, 82, 45, { bold: true, color: C.navy });
  text(s, 'lượt đánh giá', 88, 285, 350, 52, 24, { color: C.muted });
  text(s, '6.040', 470, 201, 280, 82, 45, { bold: true, color: C.navy });
  text(s, 'người dùng', 470, 285, 280, 52, 24, { color: C.muted });
  text(s, '3.883', 826, 201, 320, 82, 45, { bold: true, color: C.navy });
  text(s, 'bản ghi phim', 826, 285, 320, 52, 24, { color: C.muted });
  text(s, 'MovieLens không có lượt bấm xem, Yêu thích hay tệp video.', 88, 411, 1090, 54, 26, { color: C.ink });
  text(s, 'Ứng dụng tự ghi nhận hành vi; màn xem phim ở giai đoạn 1 là mô phỏng.', 88, 480, 1090, 78, 26, { color: C.ink });
  text(s, 'Nguồn: GroupLens, MovieLens-1M', 88, 634, 840, 30, 16, { color: C.muted });
}

// 7. Methods
{
  const s = slide('Các cách gợi ý sẽ được so sánh', 'Em bắt đầu từ cách đơn giản để có mốc so sánh, sau đó làm phương pháp dựa trên truy vấn đồ thị và LightGCN. Sau một tương tác mới, ứng dụng cập nhật kết quả bằng truy vấn hoặc xếp hạng trực tuyến; mô hình LightGCN chỉ đổi sau lần huấn luyện tiếp theo. Nguồn LightGCN: https://arxiv.org/abs/2002.02126');
  text(s, 'Phim phổ biến', 89, 181, 360, 45, 28, { bold: true, color: C.blue });
  text(s, 'Gợi ý khởi đầu cho người chưa có lịch sử.', 475, 181, 698, 68, 26);
  text(s, 'Truy vấn đồ thị', 89, 290, 360, 45, 28, { bold: true, color: C.blue });
  text(s, 'Tìm phim qua người dùng, đánh giá và thể loại liên quan.', 475, 290, 698, 80, 26);
  text(s, 'LightGCN', 89, 407, 360, 45, 28, { bold: true, color: C.blue });
  text(s, 'Học biểu diễn từ đồ thị người dùng–phim.', 475, 407, 698, 68, 26);
  text(s, 'Tương tác mới cập nhật gợi ý ngay; LightGCN được huấn luyện lại theo đợt.', 89, 570, 1090, 77, 24, { color: C.muted });
}

// 8. Roadmap
{
  const s = slide('Lộ trình giai đoạn 1: 24 tuần dự kiến', 'Thời lượng là ước lượng, không phải cam kết cứng. Các chặng đầu giúp hiểu dữ liệu và có thước đo công bằng; sau đó mới đưa vào Neo4j, học LightGCN, ghép ứng dụng và kiểm thử sản phẩm.');
  const items = [
    ['Tuần 1–6', 'Hiểu dữ liệu, tạo mốc gợi ý và thước đo'],
    ['Tuần 7–10', 'Dựng đồ thị Neo4j, gợi ý theo quan hệ'],
    ['Tuần 11–16', 'Huấn luyện và so sánh LightGCN'],
    ['Tuần 17–21', 'Ghép ứng dụng, lưu hành vi, cập nhật gợi ý'],
    ['Tuần 22–24', 'Kiểm thử, viết tài liệu và demo'],
  ];
  items.forEach(([when, what], i) => {
    const y = 174 + i * 96;
    text(s, when, 90, y, 244, 58, 26, { bold: true, color: C.blue });
    text(s, what, 352, y, 825, 74, 26);
  });
}

// 9. End product
{
  const s = slide('Kết quả bàn giao của giai đoạn 1', 'Em sẽ bàn giao một ứng dụng có thể cài và chạy lại. Khi demo, thầy có thể thử hồ sơ mới và hồ sơ mẫu, bấm Xem phim hoặc Yêu thích rồi thấy danh sách cập nhật. Song song là bảng đánh giá trên MovieLens với cùng cách chia dữ liệu, cùng tập ứng viên.');
  text(s, 'Ứng dụng', 91, 184, 480, 52, 29, { bold: true, color: C.blue });
  text(s, 'Hồ sơ mới và hồ sơ mẫu\nXem phim mô phỏng, Yêu thích\nGợi ý và lịch sử được lưu lại', 91, 256, 480, 250, 27);
  text(s, 'Bằng chứng', 655, 184, 510, 52, 29, { bold: true, color: C.blue });
  text(s, 'So sánh Recall@10, NDCG@10\nĐộ trễ từ thao tác đến gợi ý mới\nHướng dẫn chạy và tái tạo kết quả', 655, 256, 530, 260, 27);
}

// 10. Stage two / ask advisor
{
  const s = slide('Giai đoạn 2 và ý kiến của thầy', 'Sau khi giai đoạn 1 có sản phẩm hoàn chỉnh và phép đánh giá đáng tin cậy, em sẽ xác định câu hỏi nghiên cứu cho đồ án tốt nghiệp. Em có thể dùng dữ liệu khác nếu tìm được nguồn phù hợp, nhưng vẫn tận dụng kinh nghiệm và mã đánh giá đã xây. Em mong thầy góp ý về phạm vi và hướng nghiên cứu.');
  text(s, 'Sản phẩm giai đoạn 1 là nền tảng để nghiên cứu sâu hơn.', 90, 184, 1080, 110, 31, { color: C.ink });
  text(s, 'Có thể đổi bộ dữ liệu, nhưng giữ cách kiểm chứng và những phương pháp đã học.', 90, 331, 1080, 112, 29, { color: C.ink });
  text(s, 'Em mong thầy góp ý về phạm vi và hướng nghiên cứu.', 90, 507, 1080, 120, 30, { color: C.blue, bold: true });
}

await fs.mkdir(build, { recursive: true });
for (const [index, s] of deck.slides.items.entries()) {
  const n = String(index + 1).padStart(2, '0');
  const png = await deck.export({ slide: s, format: 'png', scale: 1 });
  await fs.writeFile(path.join(build, `slide-${n}.png`), new Uint8Array(await png.arrayBuffer()));
}
const draft = path.join(build, 'draft.pptx');
await (await PresentationFile.exportPptx(deck)).save(draft);
console.log(JSON.stringify({ slideCount: deck.slides.items.length, draft, previews: build }));
