from pathlib import Path
import re,json
import numpy as np
import pycolmap
from hashlib import sha256
here=Path('research/berkeley/giannini-portal-budget')
b=Path('build')
exclude={138,184,204,230,251,276,322,31,240,458,194,223,236,315,193,241,225}
for base in [b/'giannini-stair-check',b/'giannini-openings',b/'giannini-portal',b/'giannini-views/images',b/'giannini-views/images_2']:
 for p in base.rglob('*'):
  if p.is_file():
   for n in re.findall(r'(?<![0-9])\d{2,5}(?![0-9])',p.stem):
    i=int(n)
    if 1<=i<=458: exclude.add(i)
for f in (Path('research/berkeley/giannini-views/stair-check').glob('*.json')):
 def get(d):
  if isinstance(d,dict):
   for k,v in d.items():
    if k.isdigit() and 1<=int(k)<=458:exclude.add(int(k))
    get(v)
  elif isinstance(d,list):
   for v in d:get(v)
 get(json.loads(f.read_text()))
r=pycolmap.Reconstruction(b/'giannini-views/colmap/sparse/0')
ims={int(re.search(r'(\d+)\.jpeg',im.name).group(1)):im for im in r.images.values()}
a=ims[230]
def trackids(im,roi):
 c=im.camera
 return {p.point3D_id for p in im.points2D if p.has_point3D() and roi[0]*c.width<p.xy[0]<roi[2]*c.width and roi[1]*c.height<p.xy[1]<roi[3]*c.height}
target=trackids(a,[.35,.30,.65,.70])
center=np.median([r.points3D[p].xyz for p in sorted(target)],axis=0)
def view(im):
 v=im.projection_center()-center
 return v/np.linalg.norm(v)
candidates=[]
for i,im in ims.items():
 if any(abs(i-n)<=2 for n in exclude):continue
 angle=np.degrees(np.arccos(np.clip(view(im)@view(a),-1,1)))
 if not 22<=angle<=38:continue
 common=target & trackids(im,[.08,.08,.92,.92])
 candidates.append((len(common),-abs(angle-30),-i,angle))
n,_,negid,angle=max(candidates)
row={'formula':'Using only published source COLMAP observations: use central 35–65% x, 30–70% y of camera 230 as target tracks; angular separation 22–38 deg about median target XYZ, require 8–92% margin for peer track; maximize shared tracks, tiebreak closest to 30 deg then lower ID. Exclude ±2 frames of every identified previously audited, constructed, staged or labeled prior frame. Choose once, no substitution if visibility fails.',
 'source':'build/giannini-views/colmap/sparse/0','camera_file_hashes':{p.name:sha256(p.read_bytes()).hexdigest() for p in (b/'giannini-views/colmap/sparse/0').glob('*.bin')},
 'excluded_prior_image_ids':sorted(exclude),'reference_anchor':230,'reference_tracks':len(target),'qualifying_remaining_cameras':len(candidates),'chosen_frame':-negid,'angle_deg':angle,'shared_tracks_with_margin':n,'center_native':center.tolist(),'prior_reviewed_outputs':'Excluded documented W07 construction/holdouts and supplemental cameras, W12 construction/held camera, staged staircase images and label records, plus all cached W06 image and images_2 filenames. Automated provider joint camera calibration has seen every image.'}
(here/'fresh-selection.json').write_text(json.dumps(row,indent=2)+'\n')
print(-negid, angle,n,len(target),len(candidates), sorted(exclude))
