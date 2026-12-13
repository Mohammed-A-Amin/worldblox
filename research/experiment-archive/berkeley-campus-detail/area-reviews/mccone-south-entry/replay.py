import json,shutil
from pathlib import Path
from benchmark_native import once
from native_mccone_south_entry import replay_mccone_south_entry

here=Path(__file__).parent
base=here.parents[1]/'ground-photo-campus-v18-verified'
out=here/'native-preview'
out.mkdir(exist_ok=True)
source=once(base)
place=out/source.name
shutil.copy2(source,place)
shutil.copy2(source.with_name('conversion.json'),out/'conversion.json')
receipt=replay_mccone_south_entry(place,json.loads((base/'Rebuilt/geometry/manifest.json').read_bytes()))
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
