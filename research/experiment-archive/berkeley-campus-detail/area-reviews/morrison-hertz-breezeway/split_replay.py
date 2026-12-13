import json,re,shutil
from pathlib import Path
from benchmark_native import once
from native_morrison_hertz_walk import HOST,replay_morrison_hertz_walk

here=Path(__file__).resolve().parent
base=here.parents[1]/'ground-photo-campus-v18-verified'
out=here/'native-split-preview'
out.mkdir(exist_ok=True)
source=once(base)
place=out/source.name
first=here/'native-preview'/place.name
shutil.copy2(source,place)
shutil.copy2(source.with_name('conversion.json'),out/'conversion.json')
receipt=replay_morrison_hertz_walk(place,json.loads((base/'Rebuilt/geometry/manifest.json').read_bytes()),split_collision=True)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
nodes=[HOST+'_open_walk_collision',*(node for node in receipt['mesh_triangles'] if node.endswith('_collision'))]
scope='^(?:'+'|'.join(map(re.escape,nodes))+')$'
spec={'baseline':str(first),'patch':str(place),'patch_sha256':receipt['place_sha256'],
      'key':'morrison-hertz-independent-post-collision','nodes':scope}
(out/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
