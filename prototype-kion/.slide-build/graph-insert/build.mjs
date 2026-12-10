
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

const candidatePath = path.join(here,"candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
for (let i=0;i<presentation.slides.items.length;i++) {
  const preview=await presentation.render({slide:i});
  const bytes=await preview.arrayBuffer();
  await fs.writeFile(path.join(here,"check-slide-"+(i+1)+".png"), Buffer.from(bytes));
}
console.log(JSON.stringify({candidatePath, slides:presentation.slides.items.length, inserted:index+1, images:slide.images.items.length}));

