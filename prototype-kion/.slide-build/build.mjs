import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const workspaceDir = 'D:\\KING\\IT\\2026.1\\Graduation Research 2';
const skillDir = 'C:\\Users\\ADMIN\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.1110.11613\\skills\\presentations';
const buildDir = path.join(workspaceDir, 'prototype-kion', '.slide-build');
const finalDir = path.join(workspaceDir, 'prototype-kion', 'outputs');
const finalPath = path.join(finalDir, 'bao-cao-tien-do-2026-11-12.pptx');
process.env.RUNTIME_NODE_MODULES='C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\node_modules';
process.env.RUNTIME_NODE='C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\bin\\node.exe';
process.env.RUNTIME_BIN_DIR='C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\bin\\override';
process.env.RUNTIME_PYTHON='C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe';
await fs.mkdir(buildDir, {recursive:true});
await fs.mkdir(finalDir, {recursive:true});

const p = Presentation.create({slideSize:{width:1280,height:720}});
const C = {ink:'#132238', muted:'#42526A', blue:'#23658D', pale:'#F1F5F9'};
function box(slide, text, left, top, width, height, size=28, bold=false, color=C.ink, align='left') {
  const s=slide.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:{style:'solid',fill:'none',width:0}});
  s.text=text;
  s.text.style={fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',typeface:'Arial',wrap:'square',autoFit:'shrinkText',insets:0,lineSpacing:1.04};
  return s;
}
function base(title, n) {
  const s=p.slides.add(); s.background.fill='white';
  box(s,title,68,47,1135,80,41,true,C.ink);
  box(s,`Graduation Research 2  ·  12/11/2026                                      ${n}/8`,68,665,1135,25,14,false,C.muted);
  return s;
}
function row(slide, y, label, body) {
  box(slide,label,70,y,230,96,29,true,C.blue);
  box(slide,body,325,y,860,96,27,false,C.ink);
}

// 1
{
  const s=p.slides.add(); s.background.fill='white';
  box(s,'Tiến độ hệ gợi ý phim',68,163,1120,110,55,true,C.ink);
  box(s,'Graduation Research 2',68,292,1120,60,34,false,C.blue);
  box(s,'Kion · Neo4j · Đánh giá theo thời gian',68,382,1120,64,28,false,C.muted);
  box(s,'Báo cáo ngày 12/11/2026',68,635,1120,28,17,false,C.muted);
  s.speakerNotes.text='Báo cáo tiến độ từ dữ liệu và mã trong workspace D:/KING/IT/2026.1/Graduation Research 2/prototype-kion. Không tuyên bố đạt 40% khi chưa có rubric chấm tiến độ.';
}
// 2
{
  const s=base('Sản phẩm đang xây',2);
  row(s,165,'Người mới','Nhận phim phổ biến trong cộng đồng làm gợi ý khởi đầu.');
  row(s,295,'Có lịch sử','Tìm phim qua đường User → Movie → Genre → Movie và xếp hạng.');
  row(s,425,'Phản hồi mới','Bấm Xem hoặc Yêu thích được ghi nhận; danh sách được tính lại.');
  s.speakerNotes.text='Mô tả nghiệp vụ trong roadmap-giai-doan-1/main.tex. Mã giao diện Neo4j ở prototype-kion/app_neo4j.py hiện chưa xác nhận với instance đang chạy; giao diện CSV app.py đã được thử hàm gợi ý.';
}
// 3
{
  const s=base('Ba góp ý của giảng viên',3);
  row(s,160,'Phương pháp','Đã khảo sát LightGCN và Beyond Immediate Click (RecSys 2025).');
  row(s,290,'Dataset','Đã có MovieLens-1M và Kion; mẫu Kion đã từng nhập vào Neo4j.');
  row(s,420,'Đánh giá','Đã chạy hai cách gợi ý trên cùng dữ liệu test Kion.');
  s.speakerNotes.text='Khảo sát: khao-sat-phuong-phap-va-danh-gia.md. LightGCN: https://arxiv.org/abs/2002.02126. Beyond Immediate Click: https://doi.org/10.1145/3705328.3748076. Dữ liệu Kion: https://github.com/irsafilo/KION_DATASET. Chưa triển khai mô hình của hai paper.';
}
// 4
{
  const s=base('Dữ liệu Kion đã chuẩn bị',4);
  row(s,158,'Bản đầy đủ','4.137.134 tương tác phim; 759.559 người dùng; 11.813 phim.');
  row(s,293,'Mẫu Neo4j','500 User · 2.118 Movie · 6.608 WATCHED (ảnh import trước đây).');
  row(s,428,'Giới hạn','Ngày xem gần nhất theo cặp user–phim; không có log impression.');
  s.speakerNotes.text='Nguồn: data/kion-learning/data_en.zip, sample_interactions.csv, sample_films.csv. Các số liệu bản đầy đủ được đếm từ CSV nguồn ngày 12/11/2026. Trạng thái Neo4j hiện tại chưa được kết nối kiểm tra trong lượt này. README nguồn: https://github.com/irsafilo/KION_DATASET';
}
// 5
{
  const s=base('Thiết kế phép thử offline',5);
  row(s,155,'Train','Đến 04/08/2021; tạo thống kê và hồ sơ thể loại.');
  row(s,285,'Validation','05–14/08/2021; chọn trọng số cho cách gợi ý.');
  row(s,415,'Test','Từ 15/08/2021; 3.000 user, xếp đủ 11.531 phim có trong train.');
  s.speakerNotes.text='Phép thử được thực hiện bằng prototype-kion/evaluate.py, kết quả ở prototype-kion/results/evaluation.json. User đủ điều kiện có ít nhất 3 tương tác train và ít nhất một tương tác tương lai thuộc catalog train. Không lấy mẫu phim âm. Seed 42. Đây là phép chia theo thời gian; dữ liệu gốc chỉ ghi last_watch_dt của mỗi cặp user-item.';
}
// 6
{
  const s=base('Kết quả trên tập test Kion',6);
  box(s,'Phương pháp',68,186,310,65,21,true,C.ink);
  box(s,'Recall@10',410,186,190,65,21,true,C.ink);
  box(s,'NDCG@10',620,186,190,65,21,true,C.ink);
  box(s,'Recall@10\nxem sâu',830,177,190,85,21,true,C.ink);
  box(s,'NDCG@10\nxem sâu',1030,177,180,85,21,true,C.ink);
  box(s,'Phim phổ biến',68,282,310,65,25,true,C.ink);
  box(s,'0,09325',410,282,190,65,25,false,C.ink);
  box(s,'0,07067',620,282,190,65,25,false,C.ink);
  box(s,'0,10884',830,282,190,65,25,false,C.ink);
  box(s,'0,07967',1030,282,180,65,25,false,C.ink);
  box(s,'Graph + phổ biến',68,374,310,65,25,true,C.ink);
  box(s,'0,10036',410,374,190,65,25,false,C.ink);
  box(s,'0,07425',620,374,190,65,25,false,C.ink);
  box(s,'0,11228',830,374,190,65,25,false,C.ink);
  box(s,'0,08395',1030,374,180,65,25,false,C.ink);
  box(s,'Nhãn xem: 3.000 user · Nhãn xem ≥50%: 1.764 user',68,457,1140,55,23,false,C.muted);
  box(s,'Cải thiện còn nhỏ; chưa có kiểm định ý nghĩa thống kê.',68,532,1140,55,23,false,C.muted);
  s.speakerNotes.text='Nguồn số liệu: prototype-kion/results/evaluation.json do evaluate.py tạo ngày 12/11/2026. Alpha chọn trên validation là 0.25. Các con số là kết quả chạy riêng trên Kion, không lấy từ bài báo. Nhãn xem sâu là watched_pct >= 50, chỉ là proxy cho engagement. 92,9% tương tác test thuộc phim xuất hiện trong train.';
}
// 7
{
  const s=base('Bản demo và mức kiểm chứng',7);
  row(s,150,'Đã chạy','Mã đánh giá Kion đầy đủ; giao diện CSV kiểm tra logic gợi ý.');
  row(s,295,'Đã viết','Bộ nạp và truy vấn Neo4j; giao diện dùng Neo4j qua Bolt.');
  row(s,440,'Cần xác nhận','Bật instance và chạy import/check/demo trên Neo4j thực.');
  s.speakerNotes.text='Mã: prototype-kion/evaluate.py, app.py, neo4j_demo.py, app_neo4j.py. Thử offline: Python compileall, chạy evaluate.py, thử app.recommend cho user mới và user 705. Chưa thử truy vấn Neo4j trực tiếp vì instance đang tắt và không có mật khẩu trong phiên làm việc.';
}
// 8
{
  const s=base('Việc tiếp theo',8);
  row(s,160,'1','Xác nhận luồng User → Movie → Genre → Movie trên Neo4j.');
  row(s,290,'2','Thêm ItemKNN/EASE và LightGCN vào cùng giao thức đánh giá.');
  row(s,420,'3','Hoàn thiện giao diện, lưu phản hồi và đo thời gian cập nhật.');
  s.speakerNotes.text='Không quy đổi các hạng mục thành 40% nếu chưa có rubric của giảng viên. Tình trạng chi tiết ở prototype-kion/BAO_CAO_TIEN_DO.md.';
}

for (let i=0;i<p.slides.items.length;i++) {
  const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(buildDir,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
console.log('Rendered PNG previews');
const draftPath=path.join(buildDir,'draft.pptx');
await (await PresentationFile.exportPptx(p)).save(draftPath);
console.log('Exported draft PPTX');
const {finalizePresentation}=await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);
const result=await finalizePresentation({
  explicitTotalSlideCount:8,
  requiredNativeTableOwnerSlides:[],
  requiredNativeChartOwnerSlides:[],
  workspaceDir,
  candidatePath:draftPath,
  finalPath,
  pythonExecutable:'C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe',
  integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],
  fontPolicy:{basis:'design',families:['Arial']},
  verifyArtifactToolImport:true,
  receiptPath:path.join(buildDir,'validation.json'),
});
console.log(JSON.stringify({finalPath,result},null,2));
