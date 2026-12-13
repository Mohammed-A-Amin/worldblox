import json
from pathlib import Path
import shutil
import sys
from hashlib import file_digest
import xml.etree.ElementTree as ET

from replay import replay_wellman, package, children, blob, value, arrays

root = Path(__file__).parent
base = root.parent.parent / "ground-photo-campus-v11-verified"
source = next(base.glob("Roblox Studio/Campus/*.rbxlx"))
target_dir = root / "native-verification"
target_dir.mkdir(exist_ok=True)
target = target_dir / source.name

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

source_digest = digest(source)
shutil.copyfile(source, target)
shutil.copyfile(source.with_name("conversion.json"), target.with_name("conversion.json"))
receipt = replay_wellman(target, json.loads((base / "Rebuilt/geometry/manifest.json").read_text()))
assert digest(source) == source_digest
before = package(ET.parse(source))
after = package(ET.parse(target))
old_geometry = children(before["Geometry"])
new_geometry = children(after["Geometry"])
assert new_geometry.keys() - old_geometry.keys() == {"wellman_south_arch_001"}
assert all(ET.tostring(item) == ET.tostring(new_geometry[key]) for key, item in old_geometry.items())
old_meta = json.loads(value(before["manifest"]).text)
new_meta = json.loads(value(after["manifest"]).text)
assert new_meta["meshes"][:-1] == old_meta["meshes"]
assert new_meta["triangles"] == old_meta["triangles"] + receipt["triangles"]
assert json.loads(target.with_name("conversion.json").read_text()) == {"place": target.name, **new_meta}
new_row = new_meta["meshes"][-1]
assert len(arrays(new_row, blob(new_geometry[new_row["key"]]))[0]) == receipt["triangles"]

def placements(payload):
    return [row for batch in children(payload["FacadeBatches"]).values()
            for row in json.loads(value(batch).text)]

after_rows = placements(after)
assert after_rows == [row for row in placements(before) if row["id"] not in receipt["removed_procedural_ids"]]
receipt.update(status="verified local native package", source_place_sha256=source_digest,
               verified_place_sha256=digest(target), unchanged_native_geometry_chunks=len(old_geometry))
(root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
