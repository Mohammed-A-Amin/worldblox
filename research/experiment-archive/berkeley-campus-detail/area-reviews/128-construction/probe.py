import base64, re
from pathlib import Path
import numpy as np
from benchmark_native import geometry_columns, once, read
from merge_checked_native import field, group_bytes, open_mapping
from measure import BASE, FEATURE, survey_points, wall_frames

def unpack(mapping, row):
    block = group_bytes(mapping, "Geometry", row["key"])
    return base64.b64decode(b"".join(re.findall(rb'<string name="Value">([^<]+)</string>', block)), validate=True)

def station_triangles(world, edge):
    h = world[..., [0, 2]] - edge["start"]
    return np.stack((h @ edge["axis"], world[..., 1], h @ edge["outward"]), axis=-1)

def vertical_hits(triangles, station, depth):
    xz = triangles[..., [0, 2]]
    matches = ((xz.min(axis=1) <= [station,depth]) & (xz.max(axis=1) >= [station,depth])).all(axis=1)
    hits = []
    for face in triangles[matches]:
        matrix = np.vstack((face[:, 0], face[:, 2], np.ones(3)))
        if abs(np.linalg.det(matrix)) < 1e-8:
            continue
        weights = np.linalg.solve(matrix, [station, depth, 1])
        if min(weights) >= -1e-6:
            hits.append(weights @ face[:, 1])
    return np.unique(np.round(hits, 4)).tolist()

if __name__ == "__main__":
    e = wall_frames()[FEATURE + "-e0002"]
    points, classes = survey_points()
    p = station_triangles(points, e)
    for s in range(10,31):
        for y0,y1 in ((84,84.7),(84.7,86),(86,88),(88,94)):
            q = p[(abs(p[:,0]-s)<.5)&(p[:,1]>=y0)&(p[:,1]<y1)&(p[:,2]>-6)&(p[:,2]<1)]
            if len(q):
                print(s,y0,len(q),np.round(np.quantile(q[:,1:],[.1,.5,.9],axis=0),2).tolist(),end=" | ")
        print()
    origin = read(BASE/"Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"]
    with open_mapping(once(BASE)) as mapping:
        _,_,manifest = field(mapping,"manifest")
        for row in manifest["meshes"]:
            if FEATURE not in row["node"]:
                continue
            arr = station_triangles((geometry_columns(row,unpack(mapping,row))[0]+row["center"])*manifest["metersPerStud"]+origin,e)
            print(row["node"])
            for s in (17,20,21.45,23,25,28):
                print(s,[(dep,vertical_hits(arr,s,dep)) for dep in (-5,-4,-3,-2,-1,-.1,.1,1)])
