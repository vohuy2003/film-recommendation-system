import path from 'node:path';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const root = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const file = path.join(root, 'presentation', 'de-xuat-do-an-giai-doan-1.pptx');
const deck = await PresentationFile.importPptx(await FileBlob.load(file));
const result = await deck.inspect({
  select: '$.slides[*]',
  include: ['id', 'index', 'layout', 'elements.id', 'elements.kind', 'elements.text', 'notes.text'],
});
for (const rec of result.records) {
  console.log(JSON.stringify(rec));
}
