
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
const here = path.dirname(fileURLToPath(import.meta.url));
const presentation = Presentation.load(JSON.parse(await fs.readFile(path.join(here,"source.json"),"utf8")));
const graphBytes = await fs.readFile("C:/Users/ADMIN/AppData/Local/Temp/codex-clipboard-97b3badc-2065-4b15-9aff-8d7f81380ca6.png");

  if (presentation.slides.items.length !== 9) throw new Error("Cần đúng chín slide trước khi chèn đồ thị.");
  const { slide, index } = presentation.slides.insert({after:2});
  if (index !== 3) throw new Error("Đồ thị cần ở slide 4.");
  slide.background.fill = "#FFFFFF";
  const ink="#132238", blue="#23658D", muted="#42526A";
  function box(text,left,top,width,height,fontSize,{color=ink,bold=false}={}) {
    const shape=slide.shapes.add({geometry:"textbox",position:{left,top,width,height},fill:"none"});
    shape.text=text;
    shape.text.style={typeface:"Arial",fontSize,color,bold,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
    return shape;
  }
  box("Đồ thị ví dụ dùng chung",68,47,1144,80,41,{bold:true});
  slide.images.add({
    blob:new Uint8Array(graphBytes),
    contentType:"image/png",
    fit:"contain",
    alt:"Đồ thị Neo4j. An xem A, B, C, D. Bình xem A và C. Chi xem B và C. A thuộc Phiêu lưu, B thuộc Hài, C và D thuộc cả hai thể loại.",
    position:{left:68,top:145,width:744,height:490}
  });
  box("Cách đọc đồ thị",850,177,362,42,27,{bold:true,color:blue});
  box("WATCHED",850,241,362,28,22,{bold:true});
  box("Người dùng đã xem phim.",850,277,362,35,22);
  box("IN_GENRE",850,337,362,28,22,{bold:true});
  box("Phim thuộc một thể loại.",850,373,362,35,22);
  box("Ví dụ với Chi",850,451,362,37,26,{bold:true,color:blue});
  box("Chi đã xem B (50%) và C (100%).\nCần xếp hạng hai phim A và D.",850,500,362,93,22);
  box("Graduation Research 2  ·  30/11/2026",68,665,340,25,14,{color:muted});
  box("4",448,665,45,25,14,{color:muted});
  slide.speakerNotes.text="Ảnh chụp đồ thị Neo4j do người trình bày cung cấp, dùng làm ví dụ chung cho cả ba phương pháp. An xem bốn phim A, B, C, D. Bình xem A và C. Chi xem B và C. A thuộc Phiêu lưu, B thuộc Hài, C và D thuộc cả hai thể loại.";
  for (const [i,existing] of presentation.slides.items.entries()) {
    if (i < 4) continue;
    const footer = existing.shapes.items.find(s => s.position.left === 448 && s.position.top === 665 && /^\d+$/.test(s.text.toString()));
    if (!footer) throw new Error("Thiếu số trang ở slide " + (i+1));
    footer.text=String(i+1);
    footer.text.style={typeface:"Arial",fontSize:14,color:muted,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
  }


const references = [
  {page:2,top:338,key:"Recall@10",label:"Tham khảo [1] Liang et al. (2018), “Variational Autoencoders for Collaborative Filtering”.",doi:"10.1145/3178876.3186150",note:"D. Liang, R. G. Krishnan, M. D. Hoffman, and T. Jebara, “Variational Autoencoders for Collaborative Filtering,” The Web Conference, 2018, pp. 689–698. Tham khảo mẫu số Recall@K giới hạn theo min(K, số phim đúng hợp lệ)."},
  {page:2,top:597,key:"Precision@10",label:"Tham khảo [2] Liu, Fang và Wu (2023), “Dual-View Preference Learning for Adaptive Recommendation”.",doi:"10.1109/TKDE.2023.3236370",note:"Z. Liu, Y. Fang, and M. Wu, “Dual-View Preference Learning for Adaptive Recommendation,” IEEE Transactions on Knowledge and Data Engineering, vol. 35, no. 11, pp. 11316–11327, 2023. Tham khảo công thức Precision@10 ở mục 5.1.3."},
  {page:3,top:632,key:"NDCG@10",label:"Tham khảo [3] Järvelin và Kekäläinen (2002), “Cumulated Gain-Based Evaluation of IR Techniques”.",doi:"10.1145/582415.582418",note:"K. Järvelin and J. Kekäläinen, “Cumulated Gain-Based Evaluation of IR Techniques,” ACM Transactions on Information Systems, vol. 20, no. 4, pp. 422–446, 2002."},
  {page:5,top:603,key:"TopPopular",label:"Tham khảo [4] Ferrari Dacrema et al. (2021), “A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research”.",doi:"10.1145/3434185",note:"M. Ferrari Dacrema, S. Boglio, P. Cremonesi, and D. Jannach, “A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research,” ACM Transactions on Information Systems, vol. 39, no. 2, art. 20, 2021. Tham khảo baseline TopPopular ở mục 3.2.1."},
  {page:6,top:632,key:"Gợi ý theo thể loại",label:"Tham khảo [5] Pazzani và Billsus (2007), “Content-Based Recommendation Systems”.",doi:"10.1007/978-3-540-72079-9_10",note:"M. J. Pazzani and D. Billsus, “Content-Based Recommendation Systems,” in The Adaptive Web, Springer, 2007, pp. 325–341. Chương sách là nguồn cho ý tưởng chấm theo nội dung phim. Watch weight và công thức trộn độ phổ biến là quy tắc được dùng trong dự án GR2."},
  {page:8,top:602,key:"ItemKNN",label:"Tham khảo [6] Sarwar et al. (2001), “Item-Based Collaborative Filtering Recommendation Algorithms”.",doi:"10.1145/371920.372071",note:"B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, “Item-Based Collaborative Filtering Recommendation Algorithms,” Proceedings of WWW, 2001, pp. 285–295. Tham khảo cosine và xếp hạng dựa trên độ tương đồng giữa các phim. Hệ số giảm và ngưỡng đồng xem là lựa chọn trong triển khai GR2."}
];
for (const ref of references) {
  const target = presentation.slides.items[ref.page-1];
  const uri = "https://doi.org/" + ref.doi;
  const source = target.shapes.add({
    name:"Tham khảo " + ref.key,
    geometry:"textbox",
    position:{left:68,top:ref.top,width:1144,height:22},
    fill:"none",
    hyperlink:{uri,isExternal:true}
  });
  source.text = ref.label;
  source.text.style = {typeface:"Arial",fontSize:16,color:"#42526A",bold:false,alignment:"left",verticalAlignment:"middle",insets:0,wrap:"none"};
  target.speakerNotes.append("\n\n" + ref.note + "\n" + uri);
}


const benchmark = JSON.parse(await fs.readFile(path.resolve(here,"../../results/model_benchmark.json"),"utf8"));
const modelReferences = [
  {key:"ease", name:"EASE", title:"Embarrassingly Shallow Autoencoders for Sparse Data", credit:"Steck · WWW 2019", link:"https://doi.org/10.1145/3308558.3313710", height:71},
  {key:"bpr_mf", name:"BPR-MF", title:"BPR: Bayesian Personalized Ranking from Implicit Feedback", credit:"Rendle et al. · UAI 2009", link:"https://proceedings.mlr.press/r7/rendle09a.html", height:71},
  {key:"lightgcn", name:"LightGCN", title:"LightGCN: Simplifying and Powering Graph Convolution\nNetwork for Recommendation", credit:"He et al. · SIGIR 2020", link:"https://doi.org/10.1145/3397271.3401063", height:86},
  {key:"mult_vae", name:"Mult-VAE", title:"Variational Autoencoders for Collaborative Filtering", credit:"Liang et al. · WWW 2018", link:"https://doi.org/10.1145/3178876.3186150", height:71},
  {key:"lightgcl", name:"LightGCL", title:"LightGCL: Simple Yet Effective Graph Contrastive Learning\nfor Recommendation", credit:"Cai et al. · ICLR 2023", link:"https://openreview.net/forum?id=FKXVK9dyMM", height:86}
];
const last = presentation.slides.add({width:1280,height:720});
last.background.fill = "#FFFFFF";
function benchmarkBox(text,left,top,width,height,fontSize,bold,color) {
  const s = last.shapes.add({geometry:"textbox",position:{left,top,width,height},fill:"none"});
  s.text = text;
  s.text.style = {typeface:"Arial",fontSize,bold,color,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
}
benchmarkBox("Kết quả của năm mô hình gợi ý trên Kion",68,47,1144,80,41,true,"#132238");
benchmarkBox("Graduation Research 2  ·  30/11/2026",68,665,340,25,14,false,"#42526A");
benchmarkBox("11",448,665,45,25,14,false,"#42526A");
const fmt = value => value.toFixed(5).replace(".",",");
const resultValues = [["Mô hình","Bài báo tham khảo","Recall@10\n(H/M)","NDCG@10"]];
for (const model of modelReferences) {
  const row=benchmark.splits.test[model.key].all.watch;
  if (row.users !== 3000 || !Number.isFinite(row.recall_at_10) || !Number.isFinite(row.ndcg_at_10)) throw new Error("Unexpected Kion test results for " + model.name);
  resultValues.push([model.name,model.title + "\n" + model.credit,fmt(row.recall_at_10),fmt(row.ndcg_at_10)]);
}
const heights=[57,...modelReferences.map(model=>model.height)];
const summaryTable=last.tables.add({rows:resultValues.length,columns:4,left:68,top:160,width:1144,height:heights.reduce((a,b)=>a+b,0),columnWidths:[150,658,168,168],values:resultValues});
summaryTable.styleOptions={headerRow:false,bandedRows:false,firstColumn:false};
summaryTable.borders.assign({style:"solid",width:1,fill:"#D6E1EB"});
for (const [r,row] of resultValues.entries()) {
  summaryTable.rows[r].height=heights[r];
  for (const [c] of row.entries()) {
    const cell=summaryTable.getCell(r,c);
    cell.fill=r===0?"#23658D":r%2===0?"#FFFFFF":"#F1F5F9";
    cell.text.style={typeface:"Arial",fontSize:r===0?22:c===1?20:23,bold:r===0||c!==1,color:r===0?"#FFFFFF":"#132238",alignment:c<2?"left":"center",verticalAlignment:"middle"};
  }
}
last.speakerNotes.text = "Kết quả từ prototype-kion/results/model_benchmark.json, khóa splits.test.<model>.all.watch. Tập test Kion gồm 3.000 người có từ 3 tương tác trong train và 11.531 phim ứng viên. Recall@10 trong bảng lấy từ phép chấm benchmark đã lưu. H là số phim đúng trong top 10, M là số phim đúng hợp lệ trong tập test của người dùng. Benchmark dùng H/M. Các slide phương pháp trước dùng H/min(10, M). Điểm LightGCN là cấu hình d64-l2 của benchmark chung.\n\nNguồn bài báo\n" + modelReferences.map(m => m.name + " — " + m.title.replace("\n"," ") + " — " + m.credit + "\n" + m.link).join("\n\n");



const kion = presentation.slides.add({width:1280,height:720});
kion.background.fill = "#FFFFFF";
const dataInk="#132238", dataBlue="#23658D", dataMuted="#42526A", dataPale="#F1F5F9";
function kionText(text,left,top,width,height,fontSize,{color=dataInk,bold=false}={}) {
  const shape=kion.shapes.add({geometry:"textbox",position:{left,top,width,height},fill:"none"});
  shape.text=text;
  shape.text.style={typeface:"Arial",fontSize,color,bold,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
}
const sample = JSON.parse(await fs.readFile(path.join(here,"kion-sample-titles.json"),"utf8"));
if (sample.rows.length !== 10 || sample.rows.some(row=>row.length!==5)) throw new Error("Expected 10 source rows with 5 fields");
const totalRows=sample.count.toLocaleString("vi-VN");
kionText("Bộ dữ liệu Kion",68,47,1144,80,41,{bold:true});
kionText("Tệp interactions.csv có "+totalRows+" dòng dữ liệu. Bên dưới là 10 dòng đầu tiên.",68,139,1144,38,24,{color:dataMuted});
const descriptions=["Mã người dùng","Mã nội dung","Ngày xem gần nhất","Thời lượng (giây)","Tỷ lệ đã xem (%)"];
const headers=sample.header.map((field,i)=>i===1?"Tên phim / chương trình":field+"\n"+descriptions[i]);
const values=[headers,...sample.rows];
const sampleTable=kion.tables.add({rows:11,columns:5,left:68,top:195,width:1144,height:431,columnWidths:[185,355,218,192,194],values});
sampleTable.styleOptions={headerRow:false,bandedRows:false,firstColumn:false};
sampleTable.borders.assign({style:"solid",width:1,fill:"#D6E1EB"});
for (const [r,row] of values.entries()) {
  sampleTable.rows[r].height=r===0?61:37;
  for (const [c] of row.entries()) {
    const cell=sampleTable.getCell(r,c);
    cell.fill=r===0?dataBlue:r%2===0?"#FFFFFF":dataPale;
    cell.text.style={typeface:"Arial",fontSize:r===0?19:21,bold:r===0,color:r===0?"#FFFFFF":dataInk,alignment:c===1?"left":"center",verticalAlignment:"middle"};
  }
}
kionText("Graduation Research 2  ·  30/11/2026",68,665,340,25,14,{color:dataMuted});
const datasetReference = kion.shapes.add({
  name:"Nguồn dữ liệu Kion",
  geometry:"textbox",
  position:{left:68,top:635,width:1144,height:21},
  fill:"none",
  hyperlink:{uri:"https://github.com/irsafilo/KION_DATASET",isExternal:true}
});
datasetReference.text = "Nguồn dữ liệu  MTS Kion Dataset (Petrov et al., 2022)";
datasetReference.text.style = {typeface:"Arial",fontSize:16,color:dataMuted,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"none"};
kionText("2",448,665,45,25,14,{color:dataMuted});
kion.speakerNotes.text="Nguồn: https://github.com/irsafilo/KION_DATASET\nSố dòng và 10 bản ghi đầu lấy từ data_en/interactions.csv trong data/kion-learning/data_en.zip. Số dòng không tính tiêu đề. Bảng hiển thị tên gốc title_orig từ items_en.csv, nối theo item_id, và dùng title nếu tên gốc bị thiếu. Các cột còn lại giữ nguyên giá trị từ interactions.csv. Mỗi dòng mô tả một cặp người dùng–nội dung. Ngày là ngày xem gần nhất, total_dur là tổng thời lượng tính bằng giây, watched_pct là tỷ lệ phần nội dung đã xem.";

const order = (await presentation.inspect({select:"$.slides[*]",include:["id"]})).records.map(row=>row.id);
if (order.length !== 12) throw new Error("Unexpected slide count before inserting Kion intro: "+order.length);
presentation.slides.reorder([order[0], order.at(-1), ...order.slice(1,-1)]);
if (presentation.slides.items[1].id !== kion.id) throw new Error("Kion data is not the second slide");
for (const [idx,slide] of presentation.slides.items.entries()) {
  if (idx === 1) continue;
  const footer = slide.shapes.items.find(s => s.position.left === 448 && s.position.top === 665 && /^\d+$/.test(s.text.toString()));
  if (!footer) throw new Error("Page number missing from slide " + (idx+1));
  footer.text = String(idx+1);
  footer.text.style = {typeface:"Arial",fontSize:14,color:dataMuted,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
}

const candidatePath = path.join(here,"candidate-kion-second.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
for (let i=0;i<presentation.slides.items.length;i++) {
  const preview=await presentation.render({slide:i});
  const bytes=await preview.arrayBuffer();
  await fs.writeFile(path.join(here,"kion-second-slide-"+(i+1)+".png"), Buffer.from(bytes));
}
console.log(JSON.stringify({candidatePath, slides:presentation.slides.items.length, inserted:index+1, images:slide.images.items.length}));

