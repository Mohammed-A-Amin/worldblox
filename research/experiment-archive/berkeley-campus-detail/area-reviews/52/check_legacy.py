from native import *
items=[]
for key,text in streamed_values(NATIVE,{"LocalFacadePlacements","FacadeBatches"}):
    data=json.loads(text)
    items.extend(row for row in (data["modules"] if key[0]=="LocalFacadePlacements" else data) if row["wall"] in {"w24025424-0-4","w24025424-0-5"})
kits=decode(NATIVE,lambda n:n in {"Kit-"+r["kit"] for r in items})
for r in items:
    x,y,z=kits["Kit-"+r["kit"]].reshape(-1,3).T
    x,y,z=[v*r.get(k+"Scale",1) for v,k in zip([x,y,z],["width","height","depth"])]
    u,v=r["along"]
    p=local(np.c_[x*u-z*v,y,x*v+z*u]+r["xyz"])
    print(r["id"],p.min(axis=0).round(3),p.max(axis=0).round(3))
