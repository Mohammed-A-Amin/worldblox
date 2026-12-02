// Supply the path of an installed Khronos glTF Validator module. No model is uploaded.
const fs = require('node:fs');
const path = require('node:path');
const validator = require(process.env.GLTF_VALIDATOR || 'gltf-validator');
async function main() {
  const folder = process.argv[2];
  const result = {};
  for (const name of ['greek-stage-local', 'greek-stage-registered']) {
    const input = fs.readFileSync(path.join(folder, name + '.glb'));
    const checked = await validator.validateBytes(new Uint8Array(input), { uri: name + '.glb' });
    const { numErrors, numWarnings, numInfos } = checked.issues;
    result[name] = { errors: numErrors, warnings: numWarnings, infos: numInfos };
    if (numErrors || numWarnings) throw Error(JSON.stringify(checked.issues));
  }
  fs.writeFileSync(path.join(folder, 'gltf-validation.json'), JSON.stringify(result, null, 2) + '\n');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
