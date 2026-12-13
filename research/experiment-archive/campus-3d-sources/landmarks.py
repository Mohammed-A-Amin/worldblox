import numpy as np, json
from scipy import ndimage
from pathlib import Path
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.buildings import _lattice
from worldblox.survey import prepare_survey
d=Path(__file__).resolve().parent;g=Grid();sv=prepare_survey(g,Path('.cache/worldblox'))
bs,sc,_=load_map(g,Path('.cache/osm'))
r=json.loads((d/'registration.json').read_text())['fit']; A=np.array(r['matrix']);tr=np.array(r['translation_m'])
old=np.maximum.reduce([np.load(d/f'{i}.npy') for i in ('c3','c4','c5','c6','c7','c8')]);mask=np.isfinite(old)
def retrieve(x,z):
 xy=np.array([np.ravel(x),np.ravel(z)])
 q=np.linalg.inv(A)@(xy-tr[:,None]);xx=np.rint(q[0]-1199.5).astype(int);yy=np.rint(q[1]-4299.5).astype(int)
 ok=(xx>=0)&(yy>=0)&(xx<old.shape[1])&(yy<old.shape[0]);value=np.full(xx.shape,np.nan);value[ok]=old[yy[ok],xx[ok]];value[~np.isfinite(value)]=np.nan
 return value.reshape(np.shape(x))
x,z=np.meshgrid(np.arange(.5,g.width,1),np.arange(.5,g.height,1));v=retrieve(x,z)
land={'observed_centres_in_aoi':int(np.isfinite(v).sum()),'grid_centres':v.size,'vrml_native_grid_measured_sites':int(mask.sum()),'grid_area_m2':g.width*g.height,'dimensions_m':[g.width,g.height],'buildings':[],'terrain':[]}
# Absolute peak heights on a modern survey and historical mesh differ due to registration/datums. Exposed-ground local median anchored at each landmark.
for i,p,t in bs:
 if not ('South Hall'==t.get('name') or 'Sather Tower'==t.get('name') or 'Doe Memorial Library'==t.get('name') or 'Doe Library'==t.get('name')):continue
 xy=_lattice(p.buffer(-2),1)
 if not len(xy):continue
 x,z=xy.T;h=retrieve(x,z); newer=sv.surface(x,z); inter=np.isfinite(h+newer)
 ring=_lattice(p.buffer(35).difference(p.buffer(3)),2);gx,gz=ring.T;ga=sv.observed_ground(gx,gz); ground=retrieve(gx,gz); new=sv.surface(gx,gz)
 # require large, locally flat historical patch and exposed current ground in a shared neighbourhood.
 oldlocalmax=np.maximum.reduce([retrieve(gx+dx,gz+dz) for dx,dz in [(0,0),(2,0),(-2,0),(0,-2),(0,2)]])
 oldlocalmin=np.minimum.reduce([retrieve(gx+dx,gz+dz) for dx,dz in [(0,0),(2,0),(-2,0),(0,-2),(0,2)]])
 support=np.isfinite(ground+ga+new+oldlocalmax+oldlocalmin)&(new-ga<.35)&(oldlocalmax-oldlocalmin<.7)&(abs(ground-ga)<4)
 off=np.median((ga-ground)[support]) if support.any() else None
 land['buildings'].append({'id':i,'name':t.get('name'),'interior_matched':int(inter.sum()),'interior_all':len(x),'ground_compare_sites':int(support.sum()),'ground_new_minus_old_m':off,'p50_absolute_height_difference_local_corrected':np.median(abs((newer-h-off)[inter])) if inter.any() and off is not None else None,'p90_absolute_height_difference_local_corrected':np.quantile(abs((newer-h-off)[inter]),.9) if inter.any() and off is not None else None})
for ft in sc.features:
 if 'glade' in ft.tags.get('name','').lower():
  xy=_lattice(ft.geometry,1); vals=retrieve(*xy.T); land['terrain'].append({'id':ft.id,'name':ft.tags['name'],'current_centres_in_vip':int(np.isfinite(vals).sum()),'all_centres':len(vals)})
print(json.dumps(land,indent=2,default=float))
(d/'coverage-landmarks.json').write_text(json.dumps(land,indent=2,default=float))
