import numpy as np
from survey_screen import A,L,U,N
from host import OUT
from scipy.optimize import least_squares

# Commons image, concrete-pier centerline at the upper glazing head (plaza-level view).
pixels = np.array([[751,798],[1057,852],[1333,895],[1577,932],[1796,973],[1981,1002],
                   [2157,1043],[2311,1068],[2453,1093],[2579,1111],[2691,1132],[2796,1151],
                   [2896,1166]])
p = np.arange(len(pixels))
fit = least_squares(lambda c: (c[0]+c[1]*p)/(1+c[2]*p)-pixels[:,0], [750,350,.04])
print("fit",fit.x,"pixel residual",fit.fun.round(1),"balc station", ((fit.x[0]-np.array([2010,2685]))/(np.array([2010,2685])*fit.x[2]-fit.x[1])*L/12))
def show(rows,s,d,y,keep):
    print(rows,int(keep.sum()), np.round(np.quantile(np.stack((s,d,y))[:,keep], [.02,.1,.5,.9,.98],axis=1),3).T if keep.any() else [])
for yr in [2021,2018]:
    q=np.load(OUT/f"survey-{yr}.npz")["points"]
    s=(q[:,:2]-A)@U
    d=(q[:,:2]-A)@N
    y=q[:,2]
    show((yr,"plaza"),s,d,y,(s>5)&(s<37)&(d>3)&(d<7)&(y>78)&(y<81))
    show((yr,"balcony floor"),s,d,y,(s>15)&(s<37)&(d>.45)&(d<3)&(y>83)&(y<84.2))
    show((yr,"balcony rail"),s,d,y,(s>15)&(s<37)&(d>.45)&(d<3)&(y>84.3)&(y<85.2))
    show((yr,"upper roof"),s,d,y,(s>4)&(s<40)&(d>-.5)&(d<.6)&(y>90)&(y<91.5))
    for interval in [(0,4),(4,17),(17,34),(34,44)]:
        show((yr,interval,"lower close"),s,d,y,(s>interval[0])&(s<interval[1])&(d>-.3)&(d<3)&(y>79.0)&(y<81.1))
x=np.load(next(OUT.glob("*wall-finish.npy")))
s=(x[:,:,[0,2]]-A)@U
d=(x[:,:,[0,2]]-A)@N
y=x[:,:,1]
for band in [.004,.02,.15,.5,2]:
    m=(np.max(abs(d),axis=1)<band)&(np.min(s,axis=1)>-.01)&(np.max(s,axis=1)<L+.01)
    print("host",band,m.sum(),np.unique(np.round(y[m],2)), np.unique(s[m].round(2)))
mask=(s.min(1)>-.04)&(s.max(1)<L+.04)&(d.min(1)>-1.1)&(d.max(1)<.08)
norm=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
norm=norm/(np.linalg.norm(norm,axis=1)[:,None]+1e-15)
for i in np.where(mask&(abs(d).max(1)>.02))[0]:
    print(i, "s",s[i].round(2),"d",d[i].round(2),"y",y[i].round(2),"n",norm[i].round(2))
