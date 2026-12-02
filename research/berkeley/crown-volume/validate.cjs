// Validate exactly the isolated crown/trunk assemblies used to measure radial geometry.
const fs = require('node:fs/promises')
const path = require('node:path')
const crypto = require('node:crypto')
async function main() {
  const [build, directory, validatorPath] = process.argv.slice(2)
  const validator = require(validatorPath)
  const out = {}
  for (const region of ['berkeley','oakland']) {
    const receipt = JSON.parse(await fs.readFile(path.join(directory, region + '-control.json')))
    out[region] = {}
    for (const [method, digest] of Object.entries(receipt.geometries)) {
      const b = await fs.readFile(path.join(build, region, method + '.glb'))
      if (crypto.createHash('sha256').update(b).digest('hex') !== digest)
        throw new Error('Changed candidate ' + region + ' ' + method)
      const {issues} = await validator.validateBytes(new Uint8Array(b))
      out[region][method] = {errors:issues.numErrors, warnings:issues.numWarnings, sha256:digest}
      if (issues.numErrors || issues.numWarnings) throw new Error('Invalid crown asset')
    }
  }
  await fs.writeFile(path.join(directory,'validation.json'),JSON.stringify({validator:validator.version(),checks:out},null,2)+'\n')
}
main().catch(e => {console.error(e);process.exitCode=1})
