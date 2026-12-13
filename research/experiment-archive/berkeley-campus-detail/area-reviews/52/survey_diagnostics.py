from native import *
for yr in (2021,2018):
    for name in ("survey","ground-class2"):
        points=np.load(HERE/f"{yr}-{name}.npz")["points"]
        v=local(points[:,[0,2,1]]-ORIGIN)
        print(yr,name,len(v))
        for d in np.arange(-5,3,.5):
            q=v[(abs(v[:,0]-.32)<1.4)&(v[:,2]>=d)&(v[:,2]<d+.5)]
            values=q[:,1]
            if len(values):
                h=np.histogram(values,np.arange(94,115.1,.5))[0]; inds=np.flatnonzero(h)
                print(d,[(94+i*.5,int(h[i])) for i in inds],q[np.argsort(q[:,1])[:3]].round(2).tolist())
