import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
const here=path.dirname(fileURLToPath(import.meta.url));
const work=path.resolve(here,'../..');
const skill='C:/Users/ADMIN/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const tools=path.join(skill,'container_tools');
const {finalizePresentation}=await import(pathToFileURL(path.join(tools,'artifact_tool_utils.mjs')).href);
const template=path.join(work,'outputs','bao-cao-tien-do-2026-11-12.pptx');
const tableSlides=[1,2,4,6,8,10,11,12];
const output=path.join(work,'outputs','GR2-goi-y-phim-co-ten-phim-mau-kion.pptx');
const result=await finalizePresentation({
  workspaceDir:work,candidatePath:path.join(here,'candidate-kion-titles.pptx'),finalPath:output,
  pythonExecutable:'C:/Users/ADMIN/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
  integrityValidatorPath:path.join(tools,'inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(tools,'inspect_presentation_layout_geometry.py'),
  explicitTotalSlideCount:12,requiredNativeTableOwnerSlides:tableSlides,
  layoutArgs:['--expected-slide-size-emu','12192000,6858000',...tableSlides.flatMap(n=>['--require-native-table-slide',String(n)])],
  fontPolicy:{basis:'reference',families:['Arial'],referencePath:template,referenceSha256:createHash('sha256').update(await fs.readFile(template)).digest('hex')},
  verifyArtifactToolImport:true,receiptPath:path.join(here,'validation-kion-titles.json')
});
console.log(JSON.stringify(result));
