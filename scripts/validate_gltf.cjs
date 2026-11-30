// Supply the installed Khronos gltf-validator module as the second argument.
const fs = require("node:fs");
const path = require("node:path");
const dir = process.argv[2];
const validator = require(process.argv[3] || "gltf-validator");
async function run() {
  const manifest = JSON.parse(fs.readFileSync(path.join(dir,"manifest.json")));
  const records = [];
  const files = [manifest.assembly, ...manifest.tiles.map(t => t.glb)];
  if (fs.existsSync(path.join(dir, "scale-28m.glb"))) files.push("scale-28m.glb");
  for (const file of files) {
    const bytes = fs.readFileSync(path.join(dir,file));
    const report = await validator.validateBytes(new Uint8Array(bytes), {uri:file, maxIssues:0});
    const issues = report.issues;
    records.push({file, errors:issues.numErrors, warnings:issues.numWarnings,
      messages:issues.messages.filter(m => m.severity <= 1).slice(0,5)});
  }
  fs.writeFileSync(path.join(dir,"gltf-validation.json"),JSON.stringify(records,null,2)+"\n");
  const errors=records.reduce((n,r)=>n+r.errors,0);
  console.log(records.length+" GLBs validated, "+errors+" errors");
  process.exitCode=errors ? 1 : 0;
}
run().catch(error=>{console.error(error);process.exitCode=1});
