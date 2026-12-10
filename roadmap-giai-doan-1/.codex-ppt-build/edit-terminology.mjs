import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const root = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const build = path.join(root, '.codex-ppt-build');
const source = path.join(root, 'presentation', 'de-xuat-do-an-giai-doan-1.pptx');
const deck = await PresentationFile.importPptx(await FileBlob.load(source));

const edits = new Map([
  ['sh/7qp4be9c', 'Hệ khuyến nghị phim\ndựa trên Graph Database'],
  ['sh/k3yl0zql', 'Graduation Research 2: xây dựng và kiểm chứng sản phẩm'],
  ['sh/r65knqtk', 'Mục tiêu của Graduation Research 2'],
  ['sh/w3i1sfa9', 'Kiểm chứng chất lượng gợi ý và khả năng cập nhật sau tương tác.'],
  ['sh/sna103ap', 'Dữ liệu được lưu bằng Graph Database'],
  ['sh/m5kbi1oj', 'Ví dụ: tìm phim qua Graph Database'],
  ['sh/pc76hkr2', 'Ứng dụng tự ghi nhận hành vi; màn xem phim được mô phỏng.'],
  ['sh/ydkbm5sv', 'Truy vấn Graph Database'],
  ['sh/m5gvmhwn', 'Lộ trình Graduation Research 2'],
  ['sh/9gzml0nq', 'Kết quả của Graduation Research 2'],
  ['sh/ydcnatkn', 'Điểm cần thầy góp ý'],
  ['sh/xc3mho32', 'Phạm vi chức năng: mô phỏng xem phim đến mức nào?'],
  ['sh/cbu58j2h', 'Đánh giá gợi ý khi MovieLens chỉ có điểm sao.'],
  ['sh/zelojyl8', 'Trọng tâm giữa Graph Database và LightGCN.'],
]);

for (const [id, value] of edits) {
  const target = deck.resolve(id);
  if (!target) throw new Error(`Missing editable shape ${id}`);
  target.text = value;
}

const notes = [
  'Em đề xuất hệ gợi ý phim dựa trên Graph Database. Buổi này em trình bày sản phẩm và kế hoạch thực hiện trong Graduation Research 2.',
  'Em muốn hoàn thành một ứng dụng chạy được, có thể giải thích từng gợi ý. Em sẽ so sánh các phương pháp trên cùng cách chia dữ liệu và kiểm tra ứng dụng phản ứng thế nào khi người dùng tương tác.',
  'Người dùng mới có danh sách khởi đầu dựa trên đánh giá của cộng đồng. Khi họ bấm Xem phim hoặc thêm Yêu thích, hệ thống lưu tín hiệu và cập nhật danh sách. Màn xem hiện được mô phỏng, chưa phát phim đầy đủ.',
  'Graph Database lưu các đối tượng và mối quan hệ. MovieLens cung cấp người dùng, phim, thể loại và lượt đánh giá. Ứng dụng bổ sung lượt bấm Xem phim và Yêu thích. Neo4j lưu mạng liên hệ; thuật toán quyết định thứ tự gợi ý. Nguồn: https://neo4j.com/docs/getting-started/data-modeling/tutorial-data-modeling/',
  'Đây là ví dụ giả định. Mai thích phim A; những người đánh giá cao A cũng đánh giá cao B, nên B là một ứng viên. Hệ thống vẫn phải xếp hạng và loại các phim Mai đã bấm xem.',
  'MovieLens-1M có 1.000.209 lượt đánh giá của 6.040 người dùng đối với 3.883 bản ghi phim. Bộ dữ liệu không có lượt bấm Xem phim, danh sách Yêu thích hay nội dung video. Ứng dụng tự ghi nhận các hành vi mới. Nguồn: https://files.grouplens.org/datasets/movielens/ml-1m-README.txt',
  'Em bắt đầu từ cách gợi ý phổ biến để có mốc so sánh, sau đó thử truy vấn Graph Database và LightGCN. Tương tác mới cập nhật kết quả qua truy vấn hoặc xếp hạng trực tuyến; LightGCN chỉ đổi sau lần huấn luyện tiếp theo. Nguồn LightGCN: https://arxiv.org/abs/2002.02126',
  'Mốc 24 tuần là ước lượng. Em bắt đầu bằng việc hiểu dữ liệu và xác lập thước đo, rồi dựng Graph Database, học LightGCN, ghép ứng dụng và kiểm thử.',
  'Em sẽ bàn giao ứng dụng có thể cài và chạy lại. Khi demo, thầy có thể thử hồ sơ mới và hồ sơ mẫu, bấm Xem phim hoặc Yêu thích rồi xem gợi ý cập nhật. Bảng đánh giá dùng cùng cách chia dữ liệu và cùng tập ứng viên.',
  'Em muốn xin ý kiến thầy về mức mô phỏng chức năng xem phim, cách đánh giá khi MovieLens chỉ có điểm sao, và trọng tâm hợp lý giữa Graph Database với LightGCN.',
];
if (notes.length !== deck.slides.items.length) throw new Error('Speaker-note count mismatch');
deck.slides.items.forEach((slide, i) => { slide.speakerNotes.text = notes[i]; });

const check = await deck.inspect({
  select: '$.slides[*]',
  include: ['id', 'index', 'elements.text', 'notes.text'],
});
const allText = check.records.map(r => JSON.stringify(r)).join('\n');
if (/giai đoạn\s*[12]|cơ sở dữ liệu đồ thị/i.test(allText)) {
  throw new Error('Old terminology remains in the revised deck');
}

for (const [i, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1 });
  await fs.writeFile(path.join(build, `revised-slide-${String(i + 1).padStart(2, '0')}.png`), new Uint8Array(await png.arrayBuffer()));
}
const draft = path.join(build, 'draft-graduation-research-2.pptx');
await (await PresentationFile.exportPptx(deck)).save(draft);
console.log(JSON.stringify({ slides: deck.slides.items.length, draft, replacements: edits.size }));
