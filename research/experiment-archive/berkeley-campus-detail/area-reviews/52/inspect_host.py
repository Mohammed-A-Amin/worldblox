from native import *
chunk = decode(NATIVE, lambda n: HOST in n or (n.startswith("r03_c05") and any(s in n for s in ("ground","311059210","126485"))))
np.savez_compressed(HERE/"packed-host.npz", **chunk)
for n,t in chunk.items():
    c=local(t)
    print(n,len(t))
    if n not in ("Collision-"+HOST, HOST+"-wall-finish"): continue
    for d in [(-3,-.3),(-.3,.3),(.3,3),(3,9),(9,12)]:
        mask=np.all((abs(c[:,:,0])<3.6) & (c[:,:,2]>=d[0]) & (c[:,:,2]<d[1]) & (c[:,:,1]<104),axis=1)
        pts=np.unique(np.round(c[mask].reshape(-1,3),2),axis=0)
        print(d,len(pts),pts[:45].tolist())
