"""Verify the post-pack Physics clerestory without changing the archived input."""
from hashlib import sha256
from pathlib import Path
import shutil
import sys

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import once, read
from native_physics_clerestory import replay_packed_physics_clerestory
from surveyed_crossings import checksum
from worldblox.export import write_json

here = Path(__file__).resolve().parent
build = here.parents[1]/(sys.argv[1] if len(sys.argv)>1 else "ground-photo-campus-v2")
output = here/("packed-verification-"+build.name)
output.mkdir(exist_ok=True)
source = once(build)
target = output/source.name
shutil.copyfile(source,target)
shutil.copyfile(source.with_name("conversion.json"),output/"conversion.json")
receipt = replay_packed_physics_clerestory(target, read_manifest(build), here)
before = read(source.with_name("conversion.json"))
after = read(target.with_name("conversion.json"))
assert before["meshes"] == after["meshes"][:-2]
assert all(before[key]==after[key] for key in before.keys()-{"meshes","triangles"})
assert after["triangles"]-before["triangles"]==88
assert {mesh["node"] for mesh in after["meshes"][-2:]}==set(receipt["nodes"])
assert all(not mesh["walkable"] for mesh in after["meshes"][-2:])
assert checksum(target)==receipt["place_sha256"] and checksum(source)==receipt["input_place_sha256"]
changed = {mesh["key"] for mesh in after["meshes"][-2:]}
parts = {"Geometry","Images","LocalFacadePlacements","FacadeBatches"}

def hashes(path):
    return {shape:sha256(data.encode()).hexdigest() for shape,data in streamed_values(path,parts)
            if shape[0]!="Geometry" or shape[1] not in changed}
baseline = hashes(source)
assert baseline == hashes(target)
report = {"retained_native_values":len(baseline),"receipt":receipt}
write_json(output/"packed-readback.json",report)
print(report)
