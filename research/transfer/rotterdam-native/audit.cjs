// Validate the byte-identical native solids used by the paired Dutch roof grader.
const fs = require('node:fs/promises')
const path = require('node:path')
const crypto = require('node:crypto')

async function main() {
  const [folder, validatorPath, output] = process.argv.slice(2)
  const validator = require(validatorPath)
  const run = JSON.parse(await fs.readFile(path.join(folder, 'run.json')))
  const checks = {}
  for (const [id, info] of Object.entries(run.features)) {
    if (info.status !== 'exported') continue
    const bytes = await fs.readFile(path.join(folder, id + '.glb'))
    if (crypto.createHash('sha256').update(bytes).digest('hex') !== info.sha256)
      throw new Error('Native asset changed for ' + id)
    const {issues} = await validator.validateBytes(new Uint8Array(bytes))
    checks[id] = {
      sha256: info.sha256, solid_triangles: info.triangles, min_area_m2: info.min_area_m2,
      errors: issues.numErrors, warnings: issues.numWarnings,
    }
  }
  await fs.writeFile(output, JSON.stringify({validator: validator.version(), checks}, null, 2) + '\n')
  if (Object.values(checks).some(c => c.errors || c.warnings))
    throw new Error('Invalid glTF output')
  console.log(Object.keys(checks).length + ' native solids verified')
}
main().catch(e => {console.error(e); process.exitCode = 1})
