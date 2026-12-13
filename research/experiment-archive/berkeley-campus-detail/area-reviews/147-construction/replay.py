"""Fit and verify a scoped native Lower Hearst Structure improvement."""
import base64
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import laspy
import numpy as np
from pyproj import Transformer

from benchmark_native import geometry_columns, once, read
from merge_checked_native import additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
SITE = OUT.parents[1]
BASE = SITE / "ground-photo-campus-v16-verified"
FEATURE = "w28997603"
EDGE = FEATURE + "-e0003"
WALL = "r00_c03_w28997603_0_0_0_building-wall-finish"
LAZ = ROOT / "build/roofer-campus-full-density" / FEATURE / "unaltered.laz"
EDGES = ROOT / "build/wall-observability/edges.json"
FRAME = read(EDGES)["features"][EDGE]
BUILD = read(BASE / "Rebuilt/geometry/manifest.json")
ORIGIN = np.asarray(BUILD["assembled_origin_east_up_south_m"])


def unpack(mapping, row):
    block = group_bytes(mapping, "Geometry", row["key"])
    return base64.b64decode(b"".join(re.findall(rb'<string name="Value">([^<]+)</string>', block)), validate=True)


def to_frame(world):
    xy = world[..., [0, 2]] - FRAME["start"]
    return np.stack((xy @ FRAME["axis"], world[..., 1], xy @ FRAME["outward"]), axis=-1)


def survey():
    cloud = laspy.read(LAZ)
    lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(cloud.x, cloud.y)
    w, s, e, n = BUILD["bounds_wsen"]
    x = (lon - w) * BUILD["width_m"] / (e - w)
    z = (n - lat) * BUILD["height_m"] / (n - s)
    return to_frame(np.column_stack((x, cloud.z, z))), np.asarray(cloud.classification)


def native_wall(mapping, manifest):
    row, = [r for r in manifest["meshes"] if r["node"] == WALL]
    xyz = geometry_columns(row, unpack(mapping, row))[0]
    return to_frame((xyz + row["center"]) * manifest["metersPerStud"] + ORIGIN)


KEY = "w28997603-hearst-lower-deck-fascia"
NODE = "r00_c03_" + KEY
PHOTOS = [
    (SITE / "kartaview-ground-pilot/street-332130041.jpg",
     "https://api.kartaview.org/2.0/photo/332130041", "2018 Hearst Avenue view identifies the stacked, rounded, projecting deck edges."),
    (OUT / "lowerHearst.jpg", "https://www.berkeley.edu/wp-content/uploads/2024/04/lowerHearst.jpg",
     "Berkeley's campus map detail shows the warm gray concrete and curved underside at street height."),
]


def fit_fascia():
    points, classes = survey()
    s, y, d = points.T
    holdout = (np.floor(s / 2).astype(int) % 4) == 0
    region = (s >= .25) & (s <= 103.75) & (d > .60) & (d < 1.42) & (classes != 2)
    levels = [98.81, 98.89, 98.99, 99.17, 99.23, 99.29, 99.33]
    fits, statistics = [], []
    for level in levels:
        selected = region & (abs(y - level) < .035)
        train, check = selected & ~holdout, selected & holdout
        slope, intercept = np.polyfit(s[train], d[train], 1)
        p90 = float(np.quantile(abs(d[check] - (slope*s[check] + intercept)), .9))
        assert check.sum() >= 12 and p90 < .18, (level, check.sum(), p90)
        fits.append((slope, intercept))
        statistics.append(dict(elevation_m=level, fit_points=int(train.sum()), withheld_points=int(check.sum()),
                               slope=float(slope), depth_at_station_zero_m=float(intercept), depth_error_p90_m=p90))
    return levels, fits, statistics


def fascia_triangles(levels, fits):
    import trimesh

    # Returns extending into the wall close the survey-supported visible profile.
    vertices = []
    for station in (.25, 103.75):
        profile = [(levels[0], -.06)]
        profile.extend((y, slope*station + offset) for y, (slope, offset) in zip(levels, fits, strict=True))
        profile.append((levels[-1], -.06))
        for elevation, depth in profile:
            x, z = np.asarray(FRAME["start"]) + station*np.asarray(FRAME["axis"]) + depth*np.asarray(FRAME["outward"])
            vertices.append([x, elevation, z])
    count = len(vertices) // 2
    faces, colors = [], []
    for i in range(count):
        j = (i+1) % count
        faces.extend([(i,j,j+count),(i,j+count,i+count)])
        # Tone runs from the underside to the exposed lip, following the reference photographs.
        color = [121,115,103,255] if i < 4 else [157,150,134,255]
        colors.extend([color, color])
    for side in (0,count):
        for i in range(1,count-1):
            faces.append((side,side+i,side+i+1))
            colors.append([151,144,129,255])
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.is_volume and np.min(mesh.area_faces) > 1e-7
    return mesh.triangles, np.asarray(colors, dtype="u1")


def check_attachment(walls, band):
    # Test fixed stations across the native wall plane, at three elevations in the fascia root.
    near = walls[(abs(walls[...,2]) < .01).all(1)]
    stations = np.linspace(.25,103.75,415)
    elevations = [98.83,99.05,99.25]
    s,y = np.meshgrid(stations,elevations)
    samples = np.stack((s.ravel(),y.ravel()),axis=-1)[:,None,:]
    a,b,c = near[...,:2].transpose(1,0,2)

    def cross(u,v):
        return u[...,0]*v[...,1] - u[...,1]*v[...,0]

    winding = np.stack((cross(b-a,samples-a), cross(c-b,samples-b), cross(a-c,samples-c)))
    inside = (winding >= -1e-8).all(0) | (winding <= 1e-8).all(0)
    assert inside.any(1).all()
    min_depth = float(to_frame(band)[...,2].min())
    assert abs(min_depth + .06) < 1e-6
    return dict(host_node=WALL, host_plane_max_abs_depth_m=float(abs(near[...,2]).max()),
                root_depth_m=min_depth, contact_samples=int(inside.shape[0]), collision_added=False)


def mesh_payload(triangles, color, scale):
    import trimesh

    pos = (triangles - ORIGIN) / scale
    xyz = pos.reshape(-1,3)
    center = (xyz.max(0)+xyz.min(0))/2
    normals = trimesh.unitize(np.cross(pos[:,1]-pos[:,0], pos[:,2]-pos[:,0]))
    attrs = [pos-center, np.repeat(normals[:,None],3,axis=1), triangles[..., [0,2]],
             np.repeat(color[:,None],3,axis=1)]
    payload, counts = pack_corners(zip(attrs, ("<f4","<f4","<f4","u1"), strict=True))
    assert len(pos) <= TRIANGLE_LIMIT and np.ptp(xyz,axis=0).max() <= EXTENT_LIMIT
    return dict(node=NODE,key=KEY,tile=None,chunk=1,center=center.tolist(),counts=counts,faces=len(pos),
                maps={},doubleSided=False,walkable=False), payload, pos


def verify_bytes(base, patch, edits):
    from xml.parsers import expat

    parser = expat.ParserCreate()
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    old_cursor = new_cursor = unchanged = 0
    for start,end,replacement in [*sorted(edits),(len(base),len(base),b"")]:
        for offset in range(old_cursor,start,4<<20):
            original = base[offset:min(offset+(4<<20),start)]
            assert patch[new_cursor:new_cursor+len(original)] == original
            old_hash.update(original)
            new_hash.update(original)
            parser.Parse(original, False)
            new_cursor += len(original)
            unchanged += len(original)
        assert patch[new_cursor:new_cursor+len(replacement)] == replacement
        old_hash.update(base[start:end])
        new_hash.update(replacement)
        parser.Parse(replacement, False)
        old_cursor, new_cursor = end, new_cursor+len(replacement)
    parser.Parse(b"", True)
    assert new_cursor == len(patch)
    return old_hash.hexdigest(),new_hash.hexdigest(),unchanged


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    destination = OUT / "Lower Hearst Structure - Hearst Fascia.rbxlx"
    receipt_path = OUT / "receipt.json"
    assert not destination.exists() and not receipt_path.exists()
    base = once(BASE)
    levels, fits, statistics = fit_fascia()
    triangles, colors = fascia_triangles(levels, fits)
    staged = destination.with_suffix(".partial")
    regex = "^" + re.escape(NODE) + "$"
    with open_mapping(base) as source:
        start,end,original = field(source,"manifest")
        assert read(base.with_name("conversion.json")) == {"place":base.name,**original}
        contact = check_attachment(native_wall(source,original),triangles)
        row,payload,positions = mesh_payload(triangles,colors,original["metersPerStud"])
        lo,hi = np.asarray(original["bounds"])
        assert ((positions > lo) & (positions < hi)).all()
        manifest = {**original, "meshes":[*original["meshes"],row], "triangles":original["triangles"]+row["faces"]}
        wrapper = ET.Element("geometry")
        put_bytes(wrapper,KEY,payload)
        insert = folder_body(source,"Geometry")
        edits = [(start,end,serialized(manifest)),(insert,insert,ET.tostring(wrapper[0]))]
        try:
            write_with_edits(source,staged,edits)
            with open_mapping(staged) as patch:
                base_sha,candidate_sha,unchanged = verify_bytes(source,patch,edits)
                _,_,decoded = field(patch,"manifest")
                assert decoded == manifest and unpack(patch,row) == payload
                xyz,normals,uv,colors_decoded = geometry_columns(row,unpack(patch,row))
                assert np.array_equal(colors_decoded,np.repeat(colors[:,None],3,axis=1))
                assert np.isfinite(uv).all() and np.allclose(np.linalg.norm(normals,axis=2),1)
                error = float(np.abs(xyz+row["center"]-positions).max()*original["metersPerStud"])
                assert error < .00001
                changes,arrays,images,records = additions(
                    {**original,"meshes":original["meshes"][:]},original,decoded,source,source,patch,
                    {"nodes":regex,"key":"campus-147"})
                assert len(records) == len(arrays) == 1 and not images and not changes
                assert records[0]["node"] == NODE and records[0]["faces_after"] == row["faces"]
            staged.rename(destination)
        finally:
            staged.unlink(missing_ok=True)
    photos = [dict(path=str(p),sha256=digest(p),url=url,role=role) for p,url,role in PHOTOS]
    receipt = dict(
        status="verified_offline_native_readback", feature_id=FEATURE,
        base_path=str(base),base_sha256=base_sha,candidate_path=str(destination),candidate_sha256=candidate_sha,
        merge_spec=dict(baseline=str(base),patch=str(destination),patch_sha256=candidate_sha,
                        key="campus-147",nodes=regex,source_receipt=str(receipt_path)),
        affected_node_names=[NODE],recipe_keys=[KEY],affected_meshes=[row],changed_facade_placement_keys=[],
        sources=[*photos,dict(path=str(LAZ),sha256=digest(LAZ),role="Archived full-density UTM 10N survey crop"),
                 dict(path=str(EDGES),sha256=digest(EDGES),role="Mapped facade station frame")],
        geometry=dict(edge=EDGE,station_range_m=[.25,103.75],profile=statistics,colors="Photo-guided vertex colors"),
        physical_contact=contact,merge_readback=records,
        verification=dict(full_offline_xml_parse=True,packed_geometry_decode=True,vertex_error_m=error,
                          out_of_scope_bytes_identical=unchanged,existing_images_unchanged=True,
                          existing_collision_runtime_routes_and_bounds_unchanged=True),
        held_details=["The short returns into the existing shell are interpolated.",
                      "The lower fascia is the only upgrade. No authored garage interior or entry changes.",
                      "Checked offline. Studio was not run."])
    receipt_path.write_text(json.dumps(receipt,indent=2)+"\n")
    print(f"{destination}\n{candidate_sha}\n{contact}\nMax held-out p90: {max(r['depth_error_p90_m'] for r in statistics):.3f} m")


if __name__ == "__main__":
    main()
