"""Package a diagnostic translucent surveyed upper layer in the full campus export."""
import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
import trimesh

from li_ka_members import RoofAssembly, append_mesh
from worldblox.verify import verify


def build(base, out):
    data = json.loads(Path('research/transfer/entrance-relief/pulse-roof-surface.json').read_bytes())
    outline = shapely.from_wkb(Path('build/li-ka-roof-returns/pulse-upper-outline.wkb').read_bytes())
    package_plane(base,out,data,outline,'w669491486','survey_upper_sheet','upper_sheet',.06,[.52,.65,.69,.28])


def package_plane(base,out,data,outline,feature_id,suffix,metadata_key,thickness,color,*,simplify_m=.12):
    manifest = json.loads((base/'manifest.json').read_bytes())
    feature = next(f for f in manifest['features'] if f['id'] == feature_id)
    row = next(t for t in manifest['tiles'] if t['id'] == feature['owner'])
    ground = row['id'] + '_ground'
    origin = np.array(manifest['assembled_origin_east_up_south_m']) + row['translation_in_assembled_m']
    meshes = []
    for region in shapely.get_parts(outline.simplify(simplify_m, preserve_topology=True)):
        if region.area < 1:
            continue
        mesh = trimesh.creation.extrude_polygon(region,height=thickness,engine='earcut')
        x, y, depth = mesh.vertices.T.copy()
        xy = np.column_stack((x, y))
        plane = data['plane']
        height = (xy - data['origin']) @ plane[:2] + plane[2] - thickness + depth
        mesh.vertices = np.column_stack((x, height, y)) - origin
        mesh.invert()
        meshes.append(mesh)
    surface = trimesh.util.concatenate(meshes)
    assert surface.is_volume
    surface.visual.vertex_colors = [255,255,255,255]
    name = row['id'] + '_' + suffix
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.npz','verification.json'))
    for path in (out/'campus.glb',out/row['glb']):
        raw = RoofAssembly(path.read_bytes())
        append_mesh(raw,name,surface,ground)
        materials = raw.tree.setdefault('materials',[])
        prim, = raw.tree['meshes'][raw.nodes[name]['mesh']]['primitives']
        prim['material'] = len(materials)
        materials.append(dict(name='Diagnostic visibility approximation',alphaMode='BLEND' if color[3]<1 else 'OPAQUE',
                              pbrMetallicRoughness=dict(baseColorFactor=color,metallicFactor=0,roughnessFactor=.65)))
        raw.write(path)
    tile=out/row['glb']
    row.update(sha256=sha256(tile.read_bytes()).hexdigest(),meshes=row['meshes']+1,triangles=row['triangles']+len(surface.faces))
    feature['pieces'][0][metadata_key]=dict(node=name,source='CA_AlamedaCo_3_2021',thickness_m_assumed=thickness,opacity_assumed=color[3])
    campus=out/'campus.glb'
    manifest.update(assembly_sha256=sha256(campus.read_bytes()).hexdigest(),assembly_bytes=campus.stat().st_size)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    quality=json.loads((out/'quality.json').read_bytes())
    quality['mesh_count']+=1
    quality['triangles']+=len(surface.faces)
    quality['largest_mesh_triangles']=max(quality['largest_mesh_triangles'],len(surface.faces))
    (out/'quality.json').write_text(json.dumps(quality,indent=2))
    verify(out)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
