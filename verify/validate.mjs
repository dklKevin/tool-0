// Runs the Khronos glTF Validator on a GLB. Exit 1 if it reports any error.
// Usage: node validate.mjs <file.glb>
import { readFileSync } from 'node:fs';
import validator from 'gltf-validator';

const file = process.argv[2];
const report = await validator.validateBytes(new Uint8Array(readFileSync(file)), { maxIssues: 200 });
const { numErrors, numWarnings, numInfos, numHints, messages } = report.issues;
const severity = ['ERROR', 'WARNING', 'INFO', 'HINT'];
console.log(JSON.stringify({
  file,
  validator: report.validatorVersion,
  errors: numErrors,
  warnings: numWarnings,
  infos: numInfos,
  hints: numHints,
  messages: messages.map((m) => `${severity[m.severity]} ${m.code} ${m.pointer ?? ''} ${m.message}`),
  info: report.info,
}, null, 2));
process.exit(numErrors > 0 ? 1 : 0);
