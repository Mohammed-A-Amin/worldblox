# Matched Berkeley roof benchmark

The independent comparator used the unmodified upstream commit [`ff7984f990336da1d9f303d54b3f2e223bfdab35`](https://github.com/adpena/arnis-roblox/tree/ff7984f990336da1d9f303d54b3f2e223bfdab35), `arbx_cli` version 0.4.0, and Rust 1.94.0 on Darwin arm64. Arnis and Worldblox received the same Berkeley geographic rectangle and raw OSM snapshot. Arnis used its own terrain and building reconstruction pipeline. Worldblox used the 2021 airborne survey and aerial imagery. Ground-aligning each Arnis shell before scoring gives it the same external vertical datum. These scores describe the relative roof heights produced by each complete system. They cannot isolate the effect of Worldblox's agents from the effect of its stronger source data.

## Reproduction

Stage the map and survey by following the Worldblox generation instructions, and finish a policy search before evaluating. From the Worldblox repository root, set `ARNIS_WORK` to a fresh temporary directory. Clone the upstream source into `$ARNIS_WORK/upstream`, and check out the commit above. A Rust toolchain and the optional Python streaming reader `ijson==3.6.0` are needed for this benchmark. Set `CARGO_TARGET_DIR` to `$ARNIS_WORK/target`, then run the following commands with that Python environment active.

```sh
cargo build --locked --manifest-path "$ARNIS_WORK/upstream/rust/Cargo.toml" -p arbx_cli
python - "$ARNIS_WORK/source.json" <<'PY'
import hashlib, json, sys
from pathlib import Path

snapshot = json.loads(Path('build/experiment/split.json').read_text())['source_snapshot']['map']
elements = {}
for url, digest in sorted(snapshot.items()):
    key = hashlib.sha256(url.encode()).hexdigest()[:24] + '.json'
    raw = (Path('.cache/osm') / key).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    for row in json.loads(raw)['elements']:
        elements[row['type'],row['id']] = row
Path(sys.argv[1]).write_text(json.dumps({'elements':list(elements.values())}, separators=(',',':')))
PY
(
  cd "$ARNIS_WORK"
  target/debug/arbx_cli compile --source source.json --bbox 37.8681,-122.2670,37.8754,-122.2492 --meters-per-stud 0.28 --profile balanced --out manifest.json
  target/debug/arbx_cli validate manifest.json
)
python -m scripts.compare_arnis --manifest "$ARNIS_WORK/manifest.json" --out build/experiment/arnis-comparison.json
```

## Observed run

- The map input contained 33,523 unique OSM elements with SHA-256 `94224a9a53ade7231f11050c5750371fe5ac0d15188c6d36eaa218d18679c71a`. The Arnis compiler reported a Terrarium ground reference of 94 m. Its own validator accepted the generated manifest with 437 chunks. The manifest contained 384 unique building IDs and advertised 6,944 total features.
- The compiler logged 27 vertex-budget warnings that triggered upstream's fallback to walls-only geometry. Each of the 11 locked building IDs appeared in the manifest. The exported meshes intersected 807 of 1,113 test positions for Arnis and all 1,113 for Worldblox. Both systems were evaluated against the independent earlier airborne surface at the identical 807 paired positions. Median and 90th percentile absolute roof-height discrepancies were 3.71 m and 10.72 m for Arnis, and 0.27 m and 1.12 m for Worldblox. The JSON report retains denominators for each building, source hashes, manifest SHA-256, and the frozen policy SHA-256. Vegetation and real changes between flights can affect these proxy targets.
- The evaluation decoded upstream's emitted shell triangles directly. Arnis's separate runtime fallbacks and any Roblox rendering were outside the benchmark. Emitted triangle orientation was treated as double-sided for both formats. This benchmark does not grade façades, street-level realism, or interaction.
