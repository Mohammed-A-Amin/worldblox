"""Fit a U-shaped upper rail where a repeating slab has independent elevated returns on three sides."""
import numpy as np


def fit(data, slab, first_echo=False):
    x,d,z,cl,f,l=data.T
    a,b,h,depth=[slab[k] for k in ("start_m","end_m","height_m","outward_m")]
    good=(cl==6)|((cl==1)&(f==1)&(l==1))
    # Thin rails often produce multiple echoes; require corroboration from clean returns before accepting them.
    use=(x>a-.4)&(x<b+.4)&(d>.22)&(d<depth+.3)&(z>h+.65)&(z<h+1.65)
    if use.sum()<20:return None
    bins=np.arange(h+.65,h+1.72,.08)
    height=bins[np.argmax(np.histogram(z[use],bins)[0])]+.04
    level=use&(abs(z-height)<.13)
    if first_echo:
        level &= (cl==6)|((cl==1)&(f==1))
        if level.sum()<30:return None
    elif (good&level).sum()<3:return None
    x,d,z=x[level],d[level],z[level]
    mid=(a+b)/2
    left=(d<depth-.25)&(x<mid);right=(d<depth-.25)&(x>=mid)
    if left.sum()<4 or right.sum()<4:return None
    ends=np.median(x[left]),np.median(x[right])
    front=(x>ends[0]+.2)&(x<ends[1]-.2)
    if front.sum()<10:return None
    dist=np.median(d[front])
    if dist<.65*depth:return None
    if first_echo:
        # Test coverage along all three runs, since vegetation can also give early echoes.
        for side,pos in [(left,ends[0]),(right,ends[1])]:
            ds=d[side&(abs(x-pos)<.18)]
            if np.count_nonzero(np.histogram(ds,np.linspace(.22,dist-.15,4))[0])<2:return None
        front_x=x[front&(abs(d-dist)<.18)]
        if np.count_nonzero(np.histogram(front_x,np.linspace(ends[0],ends[1],6))[0])<4:return None
    residual=np.min(np.abs(np.stack([x-ends[0],x-ends[1],d-dist])),axis=0)
    if np.quantile(residual,.8)>.15:return None
    return dict(left_m=float(ends[0]),right_m=float(ends[1]),front_m=float(dist),
                top_m=float(np.median(z)),returns=len(z),clean_returns=int((good&level).sum()))


def meshes(feature,edge):
    from shapely.geometry import box
    from package_ledges import face_solid
    rail=feature["guard"]
    a,b,y,d=[rail[k] for k in ("left_m","right_m","top_m","front_m")]
    base=feature["height_m"]
    color=[153,153,146];parts=[]
    def add(x0,x1,h0,h1,d0,d1):
        parts.extend(face_solid(box(x0,h0,x1,h1),d0,d1,edge,color))
    add(a-.022,b+.022,y-.045,y,d-.022,d+.022)
    for s in (a,b):
        add(s-.022,s+.022,y-.045,y,.004,d)
    # Upright sections and spacing are estimates; only the top-rail lines were fitted.
    for s in np.linspace(a,b,max(2,round((b-a)/.14)+1)):
        add(s-.012,s+.012,base,y-.045,d-.012,d+.012)
    for s in (a,b):
        for outward in np.linspace(.035,d,max(2,round(d/.14)+1))[:-1]:
            add(s-.012,s+.012,base,y-.045,outward-.012,outward+.012)
    return parts
