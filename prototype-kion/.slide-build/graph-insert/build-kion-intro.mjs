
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
function kionText(text,left,top,width,height,fontSize,style={}) {
  const shape=kion.shapes.add({geometry:"textbox",position:{left,top,width,height},fill:"none",hyperlink:style.link?{uri:style.link,isExternal:true}:undefined});
  shape.text=text;
  shape.text.style={typeface:"Arial",fontSize,color:style.color??dataInk,bold:style.bold??false,alignment:style.align??"left",verticalAlignment:"middle",insets:0,wrap:"square"};
}
const dataHeading={color:dataBlue,bold:true};
kionText("Bộ dữ liệu Kion",68,47,1144,80,41,{bold:true});
kionText("Dữ liệu hành vi xem đã ẩn danh từ dịch vụ video theo yêu cầu MTS Kion.",68,140,1144,38,26,{color:dataMuted});
kionText("Quy mô gói dữ liệu công khai",68,211,590,34,27,dataHeading);
kionText("13/03–22/08/2021",775,213,437,30,21,{color:dataMuted,align:"right"});
const kionCounts = [
  ["962.179","người dùng có tương tác"],
  ["15.706","nội dung có tương tác"],
  ["5.476.251","bản ghi tương tác"]
];
for (const [idx,[count,label]] of kionCounts.entries()) {
  const left=68+388*idx;
  kion.shapes.add({geometry:"rect",position:{left,top:257,width:368,height:104},fill:dataPale});
  kionText(count,left+20,267,328,51,36,dataHeading);
  kionText(label,left+20,319,328,30,20,{color:dataMuted});
}
kionText("Dữ liệu ghi nhận",68,402,550,36,27,dataHeading);
kionText("Bản ghi theo cặp người dùng–nội dung lưu ngày xem gần nhất, tổng thời lượng và tỷ lệ đã xem.",68,444,550,56,22);
kionText("Danh mục có tên, năm phát hành và thể loại.",68,517,550,34,22);
kionText("Phạm vi đồ án",650,402,562,36,27,dataHeading);
kionText("Sau khi lọc loại film, còn 4.137.134 bản ghi tương tác trên 11.813 phim.",650,444,562,56,22);
kionText("Kho xếp hạng gồm 11.531 phim có trong tập train.",650,510,562,58,22);
kionText("Nguồn dữ liệu  Petrov et al. (2022), MTS Kion Implicit Contextualised Sequential Dataset for Movie Recommendation",68,623,1144,24,16,{color:dataMuted,link:"https://arxiv.org/abs/2209.00325"});
kionText("Graduation Research 2  ·  30/11/2026",68,665,340,25,14,{color:dataMuted});
kionText("1",448,665,45,25,14,{color:dataMuted});
kion.speakerNotes.text = "Nguồn chính thức: https://github.com/irsafilo/KION_DATASET\nA. Petrov, I. Safilo, D. Tikhonovich, and D. Ignatov, “MTS Kion Implicit Contextualised Sequential Dataset for Movie Recommendation,” RecSys CARS Workshop, 2022. https://arxiv.org/abs/2209.00325\n\nĐã kiểm tra trực tiếp gói data/kion-learning/data_en.zip. Khoảng ngày là giá trị nhỏ nhất và lớn nhất của last_watch_dt trong interactions.csv. Con số 15.706 là số nội dung riêng biệt có tương tác, theo cách đếm trong bài báo. Danh mục items_en.csv có 15.963 dòng. Sau khi lọc content_type=film, có 4.137.134 cặp tương tác, 759.559 người dùng và 11.813 phim có tương tác. Lấy train đến hết 04/08/2021, thu được 11.531 phim ứng viên. Đối chiếu prototype-kion/results/evaluation_comparison.json.";
const order = (await presentation.inspect({select:"$.slides[*]",include:["id"]})).records.map(row=>row.id);
if (order.length !== 12) throw new Error("Unexpected slide count before inserting Kion intro: "+order.length);
presentation.slides.reorder([order.at(-1), ...order.slice(0,-1)]);
if (presentation.slides.items[0].id !== kion.id) throw new Error("Kion introduction is not the first slide");
for (const [idx,slide] of presentation.slides.items.entries()) {
  if (idx === 0) continue;
  const footer = slide.shapes.items.find(s => s.position.left === 448 && s.position.top === 665 && /^\d+$/.test(s.text.toString()));
  if (!footer) throw new Error("Page number missing from slide " + (idx+1));
  footer.text = String(idx+1);
  footer.text.style = {typeface:"Arial",fontSize:14,color:dataMuted,verticalAlignment:"middle",alignment:"left",insets:0,wrap:"square"};
}

const candidatePath = path.join(here,"candidate-kion-intro.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
for (let i=0;i<presentation.slides.items.length;i++) {
  const preview=await presentation.render({slide:i});
  const bytes=await preview.arrayBuffer();
  await fs.writeFile(path.join(here,"kion-intro-slide-"+(i+1)+".png"), Buffer.from(bytes));
}
console.log(JSON.stringify({candidatePath, slides:presentation.slides.items.length, inserted:index+1, images:slide.images.items.length}));

