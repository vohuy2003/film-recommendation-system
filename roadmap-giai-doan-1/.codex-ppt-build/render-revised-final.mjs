import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const root = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const build = path.join(root, '.codex-ppt-build');
const file = path.join(root, 'presentation', 'de-xuat-graduation-research-2.pptx');
const deck = await PresentationFile.importPptx(await FileBlob.load(file));
const snapshot = await deck.inspect({ select: '$.slides[*]', include: ['elements.text', 'notes.text'] });
const content = snapshot.records.map(record => JSON.stringify(record)).join('\n');
if (/giai đoạn\s*[12]|cơ sở dữ liệu đồ thị/i.test(content)) throw new Error('Old terminology remains');
for (const [index, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1 });
  await fs.writeFile(path.join(build, `revised-final-${String(index + 1).padStart(2, '0')}.png`), new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({ slides: deck.slides.items.length, forbiddenTerms: false }));
