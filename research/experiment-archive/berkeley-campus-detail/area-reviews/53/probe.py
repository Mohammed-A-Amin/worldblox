from measure import *
from benchmark_native import geometry_columns
import base64
from collections import defaultdict

def payload_geometry(path, select):
    manifest = json.loads(next(value for _,value in streamed_values(path,{"manifest"})))
    keys = {mesh["key"]:mesh for mesh in manifest["meshes"] if select(mesh["node"])}
    packets = defaultdict(list)
    for (_,key,chunk),value in streamed_values(path,{"Geometry"},keys=keys):
        packets[key].append((chunk,value))
    triangles=defaultdict(list)
    for key,info in keys.items():
        blob=base64.b64decode("".join(value for _,value in sorted(packets[key])),validate=True)
        points=geometry_columns(info,blob)[0]
        triangles[info["node"]].append((points+info["center"])*manifest["metersPerStud"])
    meshes={}
    for name, parts in triangles.items():
        vertices = np.concatenate(parts).reshape(-1,3)
        meshes[name]=trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
    return meshes
from collections import Counter
import trimesh

if __name__ == "__main__":
    host_path = once(BUILD)
    meshes=payload_geometry(host_path,lambda node: FEATURE in node)
    for name,mesh in meshes.items():
        v=mesh.vertices+origin
        q=local(v[:,[0,2,1]]).reshape(-1,3,3)
        mask=(q[:,:,0].min(1)<22)&(q[:,:,0].max(1)>8)&(q[:,:,2].min(1)<98.85)&(q[:,:,2].max(1)>97.4)&(np.abs(q[:,:,1]).max(1)<1.55)
        print(name,len(mesh.faces),np.round(q[mask],3).tolist()[:6])
    for (kind,*_), val in streamed_values(host_path, {"FacadeBatches","LocalFacadePlacements"}):
        rows=json.loads(val)
        rows=rows["modules"] if kind=="LocalFacadePlacements" else rows
        for r in rows:
            if r["feature"]!=FEATURE: continue
            xyz=np.array(r["xyz"])+origin
            s,d,h=local(xyz.reshape(1,3)[:,[0,2,1]])[0]
            if 7<s<23 and abs(d)<2 and 91<h<102:
                print(round(s,3),round(d,3),round(h,3),r["wall"],r["kit"],r["id"])

