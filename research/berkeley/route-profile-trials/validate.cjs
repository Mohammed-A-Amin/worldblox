// Validate the three complete campus assets after replacing only stair POSITION accessors.
const fs = require('node:fs/promises')
const path = require('node:path')
const crypto = require('node:crypto')
async function main() {
  const [folder, validatorPath, report] = process.argv.slice(2)
  const validator = require(validatorPath)
  const {outputs} = JSON.parse(await fs.readFile(path.join(folder, 'run.json')))
  const checks = {}
  for (const [method, data] of Object.entries(outputs)) {
    const asset = await fs.readFile(path.join(folder, method + '.glb'))
    const sha = crypto.createHash('sha256').update(asset).digest('hex')
    if (sha !== data.sha256) throw new Error('Geometry hash changed')
    const {issues} = await validator.validateBytes(new Uint8Array(asset), {maxIssues: 8})
    checks[method] = {sha256:sha,errors:issues.numErrors,warnings:issues.numWarnings}
  }
  await fs.writeFile(report, JSON.stringify({validator:validator.version(),checks}, null, 2)+'\n')
  if (Object.values(checks).some(r => r.errors || r.warnings)) throw new Error('GLB validation issue')
}
main().catch(e => {console.error(e);process.exitCode=1})
