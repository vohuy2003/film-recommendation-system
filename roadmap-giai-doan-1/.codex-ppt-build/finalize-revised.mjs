import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const workspaceDir = 'D:\\KING\\IT\\2026.1\\Graduation Research 2\\roadmap-giai-doan-1';
const SKILL_DIR = 'C:\\Users\\ADMIN\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.1020.11127\\skills\\presentations';
const RUNTIME_PYTHON = 'C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe';
process.env.RUNTIME_NODE_MODULES = 'C:\\Users\\ADMIN\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\node_modules';
const build = path.join(workspaceDir, '.codex-ppt-build');
const output = path.join(workspaceDir, 'presentation', 'de-xuat-graduation-research-2.pptx');
const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL_DIR, 'container_tools', 'artifact_tool_utils.mjs')).href);
await fs.mkdir(path.dirname(output), { recursive: true });
const result = await finalizePresentation({
  workspaceDir,
  candidatePath: path.join(build, 'draft-graduation-research-2.pptx'),
  finalPath: output,
  explicitTotalSlideCount: 10,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, 'container_tools', 'inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(SKILL_DIR, 'container_tools', 'inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', '--validate-heading-fit'],
  fontPolicy: { basis: 'design', families: ['Arial'] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(build, 'validation-revised.json'),
});
console.log(JSON.stringify({ finalPath: result.finalPath, sha256: result.finalSha256, layoutWarnings: result.presentationLayout?.warning_count, integrityFindings: result.packageIntegrity?.finding_count }));
