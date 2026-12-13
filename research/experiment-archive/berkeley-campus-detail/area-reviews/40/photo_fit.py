"""Register each ground photo to ten individually surveyed window hoods."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SURVEY = Path('build/wall-observability')
REFERENCE = np.array([31.52, 90., 0.])
WIDTH = 1150
HEIGHT = 863
PIXEL_CENTER = np.array([WIDTH, HEIGHT]) / 2
GROUND = Path("build/berkeley-campus-detail/refined/Rebuilt/geometry/terrain")
EDGE = json.loads((SURVEY/"edges.json").read_text())["features"]["w24024512-e0002"]
POSTS = {f"r{row:02d}_c{col:02d}": np.load(GROUND/f"r{row:02d}_c{col:02d}.npy")
         for row in (1,2,3) for col in (2,3,4)}


def eye_ground(model):
    camera = REFERENCE + Rotation.from_rotvec(model[:3]).inv().apply(model[3:6])
    xy = EDGE["start"] + camera[0] * np.asarray(EDGE["axis"]) + camera[2] * np.asarray(EDGE["outward"])
    col, row = map(int, xy // 143.36)
    post = POSTS[f"r{row:02d}_c{col:02d}"]
    u, v = (xy / 143.36 % 1) * 32
    i, j = int(u), int(v)
    band = (post[j:j+2, i:i+2] * [1-(u-i),u-i]).sum(axis=1)
    ground = float(band @ [1-(v-j),v-j])
    return camera, ground


# The numbering follows the map edge from south to north.
# These are midpoints of the lit top lip, not the dark relief below the hood.
CONTROLS = {
    "commons-front": {
        "focal": 7.3 * 5633.8028169 / 25.4 * WIDTH / 1600,
        "eave_pixels": [[250,232.5],[550,251],[900,274]],
        "pixels": {4:[724,366], 3:[812,370.2], 2:[896.5,374.3], 1:[974,378.2],
                   5:[587,342.5], 6:[446.3,357.0], 7:[341.8,353.1], 8:[232.5,349.4]},
        "opening_corners": [
            [[544.2,293.8],[563.7,295.3],[564.1,336.7],[545.8,336.2]],
            [[579.5,296],[598,297.6],[598.4,338.1],[580.8,337.5]],
            [[613.3,297.8],[632.1,299.7],[632.8,339.5],[614.7,338.5]],
        ],
    },
    "commons-holdout": {
        # Sony DSC-P41 5mm EXIF. Use the documented 1/2.7-inch active width
        # as a prior and permit modest focal variation during fitting.
        "focal": 5.0 / 5.312 * WIDTH,
        "eave_pixels": [[250,249],[550,255.7],[900,269.5]],
        "pixels": {4:[721.4,369.7], 3:[809.3,370.4], 2:[892,371.7], 1:[973,372.6],
                   5:[586,347.3], 6:[444.3,366.1], 7:[341,365.6], 8:[232.9,365.5], 9:[128.4,365]},
        "opening_corners": [
            [[540.1,302.7],[558.6,302.8],[559.6,344.3],[542.1,344.2]],
            [[574.6,303.3],[592.3,304.4],[593.7,345.1],[576.6,345.0]],
            [[608.2,304.3],[626,304.6],[627.4,345.5],[610,345.2]],
        ],
    },
}


def hood_rows(points):
    selected = points[(points[:, 2] > 89.1) & (points[:, 2] < 89.8)]
    selected = selected[selected[:, 0].argsort()]
    wings = list(np.split(selected, np.where(np.diff(selected[:, 0]) > 1.1)[0] + 1))
    center = points[(points[:, 2] > 90) & (points[:, 2] < 90.6)]
    if len(wings) != 10:
        raise ValueError("Expected ten wing hoods in the primary survey")
    groups = wings[:5] + [center] + wings[5:]
    return np.array([
        [np.quantile(q[:, 0], [.01,.99]).mean(), np.median(q[:,2]), np.quantile(q[:,1], .95)]
        for q in groups
    ])


def project(q, p):
    rotation = Rotation.from_rotvec(p[:3])
    camera = rotation.apply(REFERENCE-q) + p[3:6]
    radial_sq = np.sum((camera[:, :2]/camera[:, 2, None])**2, axis=1)
    return PIXEL_CENTER + p[6] * (1 + p[7]*radial_sq[:,None]) * camera[:, :2]/camera[:, 2,None]


def unproject(pixels, p, shell):
    rotation = Rotation.from_rotvec(p[:3])
    normalized = (pixels - PIXEL_CENTER) / p[6]
    planar = normalized.copy()
    for _ in range(5):
        planar = normalized / (1 + p[7] * np.sum(planar**2, axis=1)[:,None])
    camera_direction = rotation.inv().apply(np.c_[planar, np.ones(len(pixels))])
    camera_origin = REFERENCE + rotation.inv().apply(p[3:6])
    target_distance = (camera_origin[2] - shell) / camera_direction[:,2]
    return camera_origin - target_distance[:,None] * camera_direction


def eave_rows(cloud):
    result = []
    for station in range(7,57,2):
        ledge = cloud[(abs(cloud[:,0]-station)<2)&(cloud[:,2]>=94.94)&(cloud[:,2]<=95.20)]
        tip = ledge[ledge[:,1] >= np.quantile(ledge[:,1], .90)]
        result.append(np.median(tip[:,:3],axis=0)[[0,2,1]])
    return np.asarray(result)


def eave_error(model, points, pixels):
    projected = project(points, model)[::-1]
    return np.interp(pixels[:,0], projected[:,0], projected[:,1]) - pixels[:,1]


def fit(record, rows, eaves, heldout=(), camera_height=1.65):
    hood_ids, pixels = zip(*record["pixels"].items())
    hood_ids, pixels = np.asarray(hood_ids), np.asarray(pixels)
    used = ~np.isin(hood_ids, tuple(heldout))
    f = record["focal"]
    eave_pixels = np.asarray(record["eave_pixels"])
    initial = np.array([0,0,0,0,-3,56,f,0.])
    lower = np.array([-.55,-.55,-.4,-20,-18,36,f*.91,-.20])
    upper = np.array([.55,.55,.4,20,18,80,f*1.09,.20])
    def err(p):
        reproj = (project(rows[hood_ids[used]], p)-pixels[used]).reshape(-1)
        prior = [(p[6]-f)/50, p[7]*6]
        camera, ground = eye_ground(p)
        eye_error = (camera[1] - ground - camera_height) * 10
        return np.r_[reproj, prior, eye_error]
    model = least_squares(err, initial, bounds=(lower,upper), loss="huber", f_scale=2.).x
    return model, np.linalg.norm(project(rows[hood_ids],model)-pixels,axis=1)


def main():
    primary = np.load(SURVEY/"primary_lidar.npz")["w24024512-e0002"]
    holdout = np.load(SURVEY/"evaluation_only_lidar.npz")["w24024512-e0002"]
    rows = hood_rows(primary)
    eaves = eave_rows(primary)
    heldout_eaves = eave_rows(holdout)
    # Mid-west wall returns between hoods and base exhibit a narrow inward ridge.
    central_wall = primary[
        (primary[:,0]>=28)&(primary[:,0]<=35)&(primary[:,2]>=85)&(primary[:,2]<=88)
        & (primary[:,1]<-.58)&(primary[:,1]>-.82)
    ]
    shell = float(np.median(central_wall[:,1]))
    result = {"survey_hoods_station_navd88_outward_m": rows.tolist(),
              "survey_mid_wall_offset_m": shell, "survey_mid_wall_return_count": len(central_wall),
              "photos":{}}
    for photo,record in CONTROLS.items():
        model, residual = fit(record,rows,eaves)
        loo = {number:float(fit(record,rows,eaves,[number])[1][index])
               for index,number in enumerate(record["pixels"])}
        print(photo, "pose",model.round(4),"error",residual.round(2),"LOO",np.round(list(loo.values()),2))
        camera, ground = eye_ground(model)
        print(photo, "camera origin", camera.round(3), "sampled terrain", round(ground, 3))
        print(photo, "heldout eave residual", eave_error(model, heldout_eaves, np.asarray(record["eave_pixels"])).round(2))
        mouths = []
        image = Image.open(HERE/(photo+'-scaled.png'))
        draw = ImageDraw.Draw(image)
        for number, (x,y) in record["pixels"].items():
            px,py = project(rows[[number]],model)[0]
            draw.line((x-4,y,x+4,y),fill="yellow",width=1)
            draw.line((x,y-4,x,y+4),fill="yellow",width=1)
            draw.ellipse((px-2,py-2,px+2,py+2),outline="red",width=1)
        for opening in record["opening_corners"]:
            coords = unproject(np.asarray(opening),model,shell)
            mouths.append(coords.tolist())
            draw.line([*map(tuple,opening),tuple(opening[0])],fill="#5afde6",width=1)
        image.save(HERE/(photo+'-registration.png'))
        print(photo,"mouths",np.asarray(mouths).round(3))
        independent_hood = holdout[(holdout[:,2]>90)&(holdout[:,2]<90.6)][:,:3][:,[0,2,1]]
        independent_hood_px = project(independent_hood,model)
        result["photos"][photo] = {
            "estimated_camera": model.tolist(),
            "camera_station_navd88_outward_m": camera.tolist(),
            "terrain_height_at_camera_m": ground,
            "opening_corners_with_eye_1_10_to_2_20_m": [
                [unproject(np.asarray(opening), fit(record,rows,eaves,camera_height=height)[0], shell).tolist()
                 for opening in record["opening_corners"]]
                for height in (1.1,2.2)
            ],
            "reprojection_residual_px": residual.tolist(),
            "leave_one_control_out_px": loo,
            "2018_eave_residual_px": eave_error(model, heldout_eaves, np.asarray(record["eave_pixels"])).tolist(),
            "opening_corners_station_navd88_outward_m": mouths,
            "2018_central_hood_projections_px": independent_hood_px.tolist(),
        }
    (HERE/"photo-fit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
