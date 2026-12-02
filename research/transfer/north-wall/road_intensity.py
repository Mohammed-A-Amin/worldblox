"""Render georeferenced pavement returns to check for independent crosswalk controls."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import box
from PIL import Image
from worldblox.grid import Grid
from worldblox.survey import prepare_survey
sys.path.append(str(Path(__file__).resolve().parents[1]/'return-roofs'))
from returns_fit import extract

def run(out=Path("build/north-gate-street"), bounds=(553,5,645,75)):
    grid=Grid();survey=prepare_survey(grid,Path('.cache/worldblox'))
    region=box(*bounds);west,north,east,south=bounds
    d=extract(grid,region,'CA_AlamedaCo_3_2021',classes=(1,2),point_source_ids=True,intensity=True)
    ground=survey.ground(*d[:,:2].T);d=d[np.abs(d[:,2]-ground)<.35]
    np.savez_compressed(out/'road-returns.npz',points=d)
    x,z=np.meshgrid(np.arange(west,east,.1),np.arange(north,south,.1));xy=np.column_stack([x.ravel(),z.ravel()])
    distances,ids=cKDTree(d[:,:2]).query(xy,k=4)
    raw=np.log1p(d[:,6])
    # Normalize each flight strip to reduce differences in sensor response.
    for src in np.unique(d[:,5]):
        use=d[:,5]==src;lo,hi=np.percentile(raw[use],[10,98])
        if hi>lo:raw[use]=np.clip((raw[use]-lo)/(hi-lo),0,1)
    v=np.median(raw[ids],axis=1);v[distances[:,0]>.55]=0
    Image.fromarray((255*v.reshape(x.shape)).astype('uint8')).save(out/'pavement-intensity.png')
    Image.fromarray(survey.color(x,z).astype('uint8')).save(out/'pavement-photo.png')
    print('ground returns',len(d))
if __name__=='__main__':run()
