from pathlib import Path
import sys,shutil
b=Path('build/eth3d-facade/replay')
b.mkdir(exist_ok=True)
p=Path('research/transfer/eth3d-facade').resolve()
sys.path.insert(0,str(p))
import run_construction as runner
if sys.argv[1]=='detect':
 for group in 'ab': shutil.copyfile(p/f'{group}-split.json',b/f'{group}-split.json')
 runner.HERE=b
 runner.detect_groups()
 for group in 'ab': assert (b/f'{group}-construction.json').read_bytes()==(p/f'{group}-construction.json').read_bytes()
 print('Both groups produced identical proposal bytes.')
else:
 runner.HERE=runner.BUILD=b
 runner.reconstruct_groups()
 assert (b/'sealed-geometries.json').read_bytes()==(p/'sealed-geometries.json').read_bytes()
 for m in b.glob('*.glb'): assert m.read_bytes()==(b.parent/m.name).read_bytes()
 print('Four exports and construction geometry receipts replayed byte-for-byte.')
