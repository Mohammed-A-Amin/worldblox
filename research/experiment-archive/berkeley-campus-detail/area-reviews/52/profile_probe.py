from native import *
a=np.load(HERE/"packed-host.npz")
def ray(mesh,points,direction):
    pts,index,_=mesh.ray.intersects_location(np.array(points),np.tile(direction,(len(points),1)),multiple_hits=False)
    out=np.full((len(points),3),np.nan)
    out[index]=pts
    return out
m=raw(local(a["Collision-"+HOST]))
g=raw(local(a["r03_c05_ground"]))
print("solid",m.is_volume,m.volume)
for d in [-2,-1,-.1,.1,.5,1,2,3,4,5,8,9,10]:
    xs=np.arange(-2.5,3,.5)
    q=[[x,96,d] for x in xs]
    print(d,"floor",ray(m,q,[0,-1,0])[:,1].round(2),"ceil",ray(m,q,[0,1,0])[:,1].round(2),"terrain",ray(g,[[x,120,d] for x in xs],[0,-1,0])[:,1].round(2))
