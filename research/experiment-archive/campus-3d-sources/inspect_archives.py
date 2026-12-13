import zipfile,re,io,hashlib,json,ctypes
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from worldblox.survey import prepare_survey
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.buildings import _lattice
d=Path(__file__).resolve().parent
f=ctypes.CDLL(str(d/'raster.dylib')).raster
f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_float,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
tiles={}
for p in sorted(d.glob('c*_automatic.zip')):
 with zipfile.ZipFile(p) as z:
  names=z.namelist(); model=next(n for n in names if n.endswith('.wrl'))
  lines=z.read(model).decode(); heights=np.full((826,701),-np.inf,np.float32); I=0
  verts=raw=nondeg=tex=cells=0; lo=np.full(3,np.inf);hi=-lo
  texnames=re.findall(r'url\s+"([^"]+)"',lines); jpg={Path(n).name:Image.open(io.BytesIO(z.read(n))).size for n in names if n.lower().endswith('.jpg')}
  for shape in re.split(r'\bShape\s*\{',lines)[1:]:
   xyz=re.search(r'coord\s+Coordinate\s*\{\s*point\s*\[([^\]]*)',shape).group(1)
   idx=re.search(r'coordIndex\s*\[([^\]]*)',shape).group(1)
   if not idx.strip():continue
   ps=np.fromstring(xyz,sep=' ',dtype=np.float32).reshape(-1,3)
   fs=np.fromstring(idx,sep=' ',dtype=np.int32).reshape(-1,4);assert np.all(fs[:,3]==-1) and np.min(fs[:,:3])>=0 and np.max(fs[:,:3])<len(ps)
   tri=ps[fs[:,:3]]
   good=np.any(abs(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))>1e-6,axis=1)
   lon=tri[good].reshape(-1,3)
   if len(lon):lo=np.minimum(lo,lon.min(axis=0));hi=np.maximum(hi,lon.max(axis=0))
   if 'ImageTexture' in shape:tex+=int(good.sum())
   verts+=len(ps);raw+=len(fs);nondeg+=int(good.sum())
   f(heights.ctypes.data,701,826,1199,4299,ps.ctypes.data,fs.ctypes.data,len(fs));I+=1
  key=p.name[:2];np.save(d/(key+'.npy'),heights)
  tiles[key]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'zip_bytes':p.stat().st_size,'vertices_across_shapes':verts,'indexed_triangles':raw,'nondegenerate_triangles':nondeg,'textured_nondegenerate_triangles':tex,'jpgs':len(jpg),'texture_sizes':sorted(set(jpg.values())),'all_textures_resolved':set(map(str.lower,texnames))==set(map(str.lower,jpg)),'nondegenerate_extent_xyz':[lo.tolist(),hi.tolist()],'sites_1m_projected':int(np.isfinite(heights).sum()),'other_members':[n for n in names if n!=model and not n.lower().endswith('.jpg')]}
  print(key,tiles[key],flush=True)
(d/'archive-stats.json').write_text(json.dumps(tiles,indent=2))
gr=Grid(); survey=prepare_survey(gr,Path('.cache/worldblox'))
X,Z=np.meshgrid(np.arange(.5,gr.width,1.),np.arange(.5,gr.height,1.))
sur=survey.surface(X,Z); grd=survey.ground(X,Z)
np.savez_compressed(d/'survey.npz',surface=sur,ground=grd)
_,scene,_=load_map(gr,Path('.cache/osm'))
meadows={}
for feat in scene.features:
 if 'glade' not in feat.tags.get('name','').lower():continue
 xy=_lattice(feat.geometry,1);x,z=xy.T;g=survey.observed_ground(x,z);h=survey.surface(x,z);ref=survey.reference_ground(x,z);hs=survey.reference_surface(x,z)
 keep=np.isfinite(ref+g)&(h-g<.35)&(hs-ref<.35); nir=survey.nir(x,z).astype(float);red=survey.color(x,z)[:,0].astype(float);sig=nir+red; ndvi=(nir-red)/np.maximum(sig,1)
 meadows[feat.id]={'name':feat.tags['name'],'source_tags':feat.tags,'area_m2':feat.geometry.area,'all_1m_centres':len(x),'class2_ground_centres':int(np.isfinite(g).sum()),'paired_low_surface_both_flights':int(keep.sum()),'median_absolute_ground_difference_m':np.median(abs(g[keep]-ref[keep])) if keep.any() else None,'p90_absolute_ground_difference_m':np.quantile(abs(g[keep]-ref[keep]),.9) if keep.any() else None,'nir_and_red_positive_signal':int((sig>0).sum()),'median_ndvi_paired_low_surface':np.median(ndvi[keep]) if keep.any() else None}
print(meadows)
(d/'glades.json').write_text(json.dumps(meadows,indent=2,default=float))
