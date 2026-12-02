"""Place the triangulated lattice with vehicle GPS and test the mapped wall and survey eave."""
import gzip
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageEnhance
import pycolmap as pc
from worldblox.grid import Grid
from worldblox.survey import prepare_survey

def locate():
    root=Path('build/north-gate-street')
    report=json.loads(Path(__file__).with_name('triangulated.json').read_bytes())
    model=pc.Reconstruction(root/'stereo/sparse/0')
    xyz=np.array(report['points_in_sfm'])
    up=np.median(xyz[:5]-xyz[5:10],axis=0);up/=np.linalg.norm(up)
    right=xyz[4]-xyz[0];right-=up*np.dot(up,right);right/=np.linalg.norm(right)
    axes=np.stack([right,np.cross(up,right)],axis=1)
    cams=sorted(model.images.values(),key=lambda im:im.name)
    centers=np.array([im.projection_center() for im in cams])
    meta=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
    coords={v[0]:v for v in meta['rows']}
    grid=Grid()
    gps=np.array([grid.project(float(coords[im.name[:-4]][5]),float(coords[im.name[:-4]][4])) for im in cams])
    local=centers@axes
    # Fix handedness by requiring the window column direction to point toward the western jamb.
    u,s,vt=np.linalg.svd((local-local.mean(0)).T@(gps-gps.mean(0)))
    rot=u@vt
    wall=json.load(open('build/north-gate-wall/profile.json'))
    a,b,n=map(np.array,[wall[k] for k in ('a','b','normal')]);direction=(b-a)/np.linalg.norm(b-a)
    # Both 2D rotations and reflections fit a near-linear drive. Reject the side of
    # the road opposite the mapped facade, recording both solutions below.
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    sols=[]
    for sign in [1,-1]:
        rot=u@np.diag([1,sign])@vt
        src=(local-local.mean(0))@rot
        scale=np.sum(src*(gps-gps.mean(0)))/np.sum(src**2)
        horizontal=(xyz@axes-local.mean(0))@rot*scale+gps.mean(0)
        z=(xyz@up)*scale+np.median(survey.ground(*gps.T)+1.65-(centers@up)*scale)
        face=(horizontal-a)@n;station=(horizontal-a)@direction
        sols.append(dict(gps_fit_rms_m=float(np.sqrt(np.mean(np.sum((src*scale+gps.mean(0)-gps)**2,axis=1)))),
             scale=float(scale),median_wall_offset_m=float(np.median(face)),head_stations_m=station[:5].tolist(),
             head_elevations_m=z[:5].tolist(),head_elevation_spread_m=float(np.ptp(z[:5]))))
    im=next(im for im in cams if im.name=='332129041.jpg')
    pixels=np.array([model.camera(im.camera_id).img_from_cam(im.cam_from_world()*p) for p in xyz])
    imfile=root/'stereo/images'/im.name
    photo=ImageEnhance.Brightness(Image.open(imfile)).enhance(1.6)
    d=ImageDraw.Draw(photo)
    for x,y in pixels:d.ellipse((x-5,y-5,x+5,y+5),outline='magenta',width=2)
    xy=pixels.mean(0);crop=(int(xy[0]-150),int(xy[1]-150),int(xy[0]+150),int(xy[1]+150))
    photo.crop(crop).resize((600,600)).save(root/'third-view.jpg')
    return dict(camera_height_assumed_m=1.65,possible_placements=sols,third_view_pixels=pixels.tolist())


if __name__=='__main__':print(json.dumps(locate(),indent=2))
