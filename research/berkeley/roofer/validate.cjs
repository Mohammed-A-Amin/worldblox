// Check every native building returned by the solver against the Khronos validator.
const fs = require('node:fs/promises')
const path = require('node:path')
const crypto = require('node:crypto')
const [folder, modulePath] = process.argv.slice(2)
const validator = require(modulePath || 'gltf-validator')
async function main() {
  const run = JSON.parse(await fs.readFile(path.join(folder, 'run.json')))
  const out = {}
  for (const [id, record] of Object.entries(run.features)) {
    if (record.status !== 'exported') continue
    const bytes = await fs.readFile(path.join(folder, 'models', id + '.glb'))
    if (crypto.createHash('sha256').update(bytes).digest('hex') !== record.sha256) {
      throw new Error('Changed asset ' + id)
    }
    const {issues} = await validator.validateBytes(new Uint8Array(bytes), {uri:id + '.glb'})
    out[id] = {errors:issues.numErrors, warnings:issues.numWarnings}
  }
  await fs.writeFile(path.join(folder, 'validation.json'), JSON.stringify(out)+'\n')
  if (Object.values(out).some(r => r.errors || r.warnings)) throw new Error('GLB validation issue')
  console.log(Object.keys(out).length + ' exports passed')
}
main().catch(e => {console.error(e); process.exitCode=1})
