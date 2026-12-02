"""Cut the terrain under confirmed tread spans while preserving its aerial UV mapping."""
import json
import sys
import shutil
from pathlib import Path

import numpy as np
import trimesh
import shapely
from package_stairs import RoofAssembly, digest, replace_mesh
from tread_profile import fit
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json
from worldblox.verify import verify


def bed(line, width, levels, first, last, bounds=None):
    n = len(levels)
    idx = np.arange(first,last+2)
    ds = idx*line.length/n if bounds is None else np.asarray(bounds)[idx]
    def points(at):
        return shapely.get_coordinates(shapely.line_interpolate_point(line,at))
    middle = points(ds)
    axis = points(np.minimum(line.length,ds+.01))-points(np.maximum(0,ds-.01))
    cross = axis[:,::-1]*[-1,1]/np.linalg.norm(axis,axis=1)[:,None]
    side = width*.48*cross
    floor = np.minimum(levels[np.clip(idx-1,first,last)],levels[np.clip(idx,first,last)])-.09
    verts = []
    faces = []
    for i,(a,b,h) in enumerate(zip(middle-side,middle+side,floor)):
        for xy,z in [(a,h),(b,h),(b,max(floor)+8),(a,max(floor)+8)]:
            verts.append([xy[0],z,xy[1]])
        if i:
            base = 4*(i-1)
            for j in range(4):
                k = (j+1)%4
                faces.extend([[base+j,base+k,base+4+k],[base+j,base+4+k,base+4+j]])
    end = len(verts)-4
    faces.extend([[0,2,1],[0,3,2],[end,end+1,end+2],[end,end+2,end+3]])
    volume = trimesh.Trimesh(verts,faces,process=True)
    volume.fix_normals()
    assert volume.is_volume
    return volume


def run(base,data,out):
    m,q,src = [json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    assert digest(base/"campus.glb") == m["assembly_sha256"]
    grid = Grid(m["bounds_wsen"]); _,scenery,_ = load_map(grid,Path(".cache/osm"))
    cutters = {}
    for row in data:
        fid = row["feature"]
        if fid not in src["stair_profile_trial"]:
            continue
        f = next(f for f in scenery.features if f.id == fid and f.kind=="steps")
        trial = src["stair_profile_trial"][fid]
        heights = np.asarray(trial["heights_m"]) if "heights_m" in trial else fit(row)
        ids = np.array(src["stair_profile_trial"][fid]["matched"])
        groups = np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        tile, = [t for t in grid.tiles() if t.polygon.covers(f.geometry)]
        for group in groups:
            cutters.setdefault(tile.key,[]).append(bed(f.centerline,f.geometry.area/f.centerline.length,heights,group[0],group[-1],trial.get("bounds_m")))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg"))
    assembly = RoofAssembly((base/"campus.glb").read_bytes())
    for t in m["tiles"]:
        if t["id"] not in cutters:
            continue
        name = t["id"]+"_ground"
        path = out/t["glb"]
        scene = trimesh.load_scene(path,process=False)
        mesh = scene.geometry[scene.graph[name][1]]
        offset = np.array(m["assembled_origin_east_up_south_m"])+t["translation_in_assembled_m"]
        tools = cutters[t["id"]]
        for cutter in tools:
            cutter.apply_translation(-offset)
        def design(vertices):
            return np.c_[vertices[:,[0,2]],np.ones(len(vertices))]
        coeff = np.linalg.lstsq(design(mesh.vertices),mesh.visual.uv,rcond=None)[0]
        np.testing.assert_allclose(design(mesh.vertices)@coeff,mesh.visual.uv,atol=1e-6)
        carved = trimesh.boolean.difference([mesh,*tools],engine="manifold")
        assert carved.is_volume
        carved.visual = trimesh.visual.texture.TextureVisuals(uv=design(carved.vertices)@coeff,material=mesh.visual.material)
        raw = RoofAssembly(path.read_bytes())
        for target in (raw,assembly):
            replace_mesh(target,name,carved)
        raw.write(path)
        delta = len(carved.faces)-len(mesh.faces)
        t.update(sha256=digest(path),triangles=t["triangles"]+delta)
        q["triangles"] += delta
        q["largest_mesh_triangles"] = max(q["largest_mesh_triangles"],len(carved.faces))
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    src["stair_terrain_bed"] = dict(tiles=sorted(set(src.get("stair_terrain_bed", {}).get("tiles", [])) | set(cutters)),
                                    width_fraction=.96,clearance_m=.09)
    for k,v in [("manifest",m),("quality",q),("sources",src)]:
        write_json(out/(k+".json"),v)
    verify(out)


if __name__ == "__main__":
    base,data,out = map(Path,sys.argv[1:])
    run(base,json.loads(data.read_bytes()),out)
