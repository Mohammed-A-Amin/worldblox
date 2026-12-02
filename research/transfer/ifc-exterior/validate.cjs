// Run after replay.sh from the project root. Supply an installed Khronos glTF validator module.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const validator = require(process.argv[2] || 'gltf-validator');

async function check() {
  const results = {};
  for (const name of ['nijmegen-ifc', 'digitalhub-ifc', 'digitalhub-ifc-corroborated']) {
    const folder = path.join('build', name);
    const source = JSON.parse(fs.readFileSync(path.join(folder, 'roundtrip.json')));
    const raw = fs.readFileSync(path.join(folder, 'exterior.glb'));
    if (crypto.createHash('sha256').update(raw).digest('hex') !== source.glb_sha256) {
      throw new Error(`Receipt mismatch for ${name}`);
    }
    const report = await validator.validateBytes(new Uint8Array(raw), { uri: 'exterior.glb', maxIssues: 0 });
    const {numErrors, numWarnings, numHints} = report.issues;
    if (numErrors || numWarnings) throw new Error(`${name}: ${numErrors} errors and ${numWarnings} warnings`);
    results[name] = {...source, validator_version: report.validatorVersion, gltf_errors: numErrors, gltf_warnings: numWarnings, gltf_hints: numHints};
    console.log(`${name}: ${source.components} components, ${source.triangles} triangles, ${numErrors} errors, ${numWarnings} warnings`);
  }
  results.nijmegen_construction_scan = JSON.parse(fs.readFileSync('build/nijmegen-ifc/scan-check.json'));
  if (results.nijmegen_construction_scan.glb_sha256 !== results['nijmegen-ifc'].glb_sha256) throw new Error('Scan check belongs to another export');
  fs.writeFileSync('build/nijmegen-ifc/results.json', JSON.stringify(results, null, 2)+'\n');
}
check().catch(error => { console.error(error); process.exitCode = 1; });
