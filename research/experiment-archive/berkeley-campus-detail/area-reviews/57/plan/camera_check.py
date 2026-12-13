import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
registration=json.loads((here/'registered-west.json').read_text())
rows=np.asarray(registration['contemporary_pier_station_depth_m']).reshape(3,2,2)
# Shared visible corners of the piers in the close photo. The cropped photograph does
# not show the bottom south corner of the closest pier, so one correspondence is omitted.
near_to_far=np.asarray([[[342,541],[383,557],[559,516]],[[117,443],[129,451],[276,418]],[[8,390],[19,398],[113,378]]],float)
bases=np.asarray(registration['contemporary_pair_station_depth_m']).reshape(2,2,2)
centre=np.array([570.,280.])


def ground_to_cam(points, height=0):
    return np.c_[56-np.asarray(points)[:,0],np.repeat(-height,len(points)),-np.asarray(points)[:,1]]


def project(pts, parameters, focal):
    camera=parameters[:3]
    rotation=Rotation.from_rotvec(parameters[3:]).as_matrix()
    local=(pts-camera)@rotation.T
    return local[:,:2]/local[:,2:]*focal+centre


def face_points(pair, flip):
    north,rear=pair[0]
    south,front=pair[1]
    return [(north,front),(south,front),(south,rear)] if not flip else [(south,front),(north,front),(north,rear)]


def initialization(camera,target):
    forward=np.asarray(target)-camera
    forward/= np.linalg.norm(forward)
    right=np.cross([0.,1.,0.],forward)
    right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    return np.r_[camera,Rotation.from_matrix(np.vstack([right,down,forward])).as_rotvec()]


def error(parameters,points,image,focal):
    return (project(points,parameters,focal)-image).ravel()

traces=near_to_far.reshape(-1,2)
# Closest pier corner is lower right in world station, projecting toward the right.
# Both photograph-facing hypotheses are fit to avoid picking direction by the result desired.
results=[]
mask=np.array([1,0,1,1,1,1,1,1,0],bool)
for order, flip, focal in itertools.product((rows[::-1], rows),(False,True),(650,800,825,850,875,900,925,950,975,1000,1100,1300)):
    world=np.asarray([corner for pair in order for corner in face_points(pair,flip)])
    coords=ground_to_cam(world)
    for east_cam in (4, -4):
        ini=initialization(np.array([east_cam,-1.7,-3.0]),np.array([0.,-0.7,1.5]))
        fit=least_squares(error,ini,args=(coords[mask],traces[mask],focal), max_nfev=150)
        if not fit.success or fit.x[1] > -0.6 or fit.x[1] < -3.3 or fit.x[2] >= -.05:
            continue
        width_test=[project(ground_to_cam(pair),fit.x,focal).tolist() for pair in bases]
        # Independent image points from the southern pair. For height, fit only vertical
        # translation relative to the independently registered piers.
        door=bases[1]
        door_observed=np.array([[609,394],[791,419],[609,119],[791,108]],float)
        def door_pixels(levels):
            points=np.vstack([ground_to_cam(door,level) for level in levels])
            return project(points,fit.x,focal)
        def door_error(levels):
            return (door_pixels(levels)-door_observed).ravel()
        opening=least_squares(door_error,[0.,2.15],max_nfev=50)
        door_fit={"sill_relative_to_piers_m":float(opening.x[0]),"height_m":float(opening.x[1]-opening.x[0]),
                  "reprojection_rmse_px":float(np.sqrt(np.mean(opening.fun**2)))}
        results.append(dict(focal=focal,reverse=bool(order is not rows),flip=flip,
            camera_xyz=fit.x[:3].tolist(),rmse_source_pixels=float(np.sqrt(np.mean(fit.fun**2))),
            candidate_threshold_pixels=width_test, door_estimate=door_fit))
results.sort(key=lambda row:row['rmse_source_pixels'])
accepted=[r for r in results if r['rmse_source_pixels']<5 and r['door_estimate']['reprojection_rmse_px']<9]
(here/'camera-check.json').write_text(json.dumps(accepted,indent=2)+'\n')
for row in accepted[::2]: print(row)
