"""Check shifted terrain posts against the older survey and count nearby buildings."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

folders = [Path(f) for f in sys.argv[1:]]
grid = Grid(json.loads((folders[0]/"manifest.json").read_bytes())["bounds_wsen"])
survey = prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
buildings,scene,_ = load_map(grid,Path(".cache/osm"),building_passages=True)
footprints = shapely.union_all([p for _,p,_ in buildings])
steps = shapely.union_all([f.geometry for f in scene.features if f.kind=="steps"])
out = {}
for folder in folders[1:]:
    changed = {}
    for tile in grid.tiles():
        fn = tile.key+".npy"
        old,new = [np.load(d/"terrain"/fn) for d in (folders[0],folder)]
        w,n,e,s = tile.bounds
        x,z = np.meshgrid(np.linspace(w,e,new.shape[1]),np.linspace(n,s,new.shape[0]))
        for i,j in np.argwhere(abs(new-old)>.01):
            changed[round(x[i,j],5),round(z[i,j],5)] = [old[i,j],new[i,j]]
    xy = np.array(list(changed))
    before, after = np.asarray(list(changed.values())).T
    truth = survey.reference_ground(*xy.T)
    mask = np.isfinite(truth)
    off = ~shapely.intersects_xy(steps,*xy.T)
    stats = {}
    for group,test in [('all',mask),('outside_stairs',mask & off)]:
        err_old,err_new = np.abs(before[test]-truth[test]),np.abs(after[test]-truth[test])
        stats[group] = dict(pairs=int(test.sum()),mean_before_m=float(err_old.mean()),mean_after_m=float(err_new.mean()),
                            improved_over_5cm=int((err_old-err_new>.05).sum()),worsened_over_5cm=int((err_new-err_old>.05).sum()))
    out[folder.name] = dict(changed_posts=len(xy),outside_stairs=int(off.sum()),inside_building=int(shapely.intersects_xy(footprints,*xy.T).sum()),survey=stats)
Path(__file__).with_name("count-ground-posts.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
