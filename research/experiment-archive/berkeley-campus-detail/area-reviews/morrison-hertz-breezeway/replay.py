import json,re,shutil
from pathlib import Path
from benchmark_native import once
from native_morrison_hertz_walk import replay_morrison_hertz_walk

here=Path(__file__).resolve().parent
base=here.parents[1]/'ground-photo-campus-v18-verified'
out=here/'native-preview'
out.mkdir(exist_ok=True)
source=once(base)
place=out/source.name
shutil.copy2(source,place)
shutil.copy2(source.with_name('conversion.json'),out/'conversion.json')
receipt=replay_morrison_hertz_walk(place,json.loads((base/'Rebuilt/geometry/manifest.json').read_bytes()))
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
def pattern(values):
    return '^(?:'+'|'.join(map(re.escape,values))+')$'
spec={'baseline':str(source),'patch':str(place),'patch_sha256':receipt['place_sha256'],'key':'morrison-hertz-open-walk',
      'nodes':pattern([*receipt['removed_nodes'],*receipt['mesh_triangles']]),
      'placements':pattern(receipt['removed_generic_placements'])}
(out/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
