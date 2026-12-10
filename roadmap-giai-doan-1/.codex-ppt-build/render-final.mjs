import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const root = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const file = path.join(root, 'presentation', 'de-xuat-do-an-giai-doan-1.pptx');
const build = path.join(root, '.codex-ppt-build');
const deck = await PresentationFile.importPptx(await FileBlob.load(file));
for (const [index, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1 });
  await fs.writeFile(path.join(build, `final-slide-${String(index + 1).padStart(2, '0')}.png`), new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({ slides: deck.slides.items.length, finalFile: file }));
