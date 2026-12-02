import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { MeshoptSimplifier } = await import(pathToFileURL(process.argv[2]).href);
await MeshoptSimplifier.ready;
const output = {};
const patches = JSON.parse(readFileSync(0, 'utf8'));
for (const p of patches) {
  const indices = Uint32Array.from(p.indices);
  const points = Float32Array.from(p.vertices);
  const arms = {};
  for (const [name, flags] of [
    ['unlocked', ['ErrorAbsolute']],
    ['locked', ['ErrorAbsolute', 'LockBorder']],
  ]) {
    const [reduced, error] = MeshoptSimplifier.simplify(
      indices, points, 3, Math.min(indices.length, p.target * 3), 0.02, flags,
    );
    arms[name] = { indices: Array.from(reduced), estimated_error_m: error };
  }
  output[p.key] = arms;
}
process.stdout.write(JSON.stringify(output));
