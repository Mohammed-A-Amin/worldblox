from candidate import *
a=np.load(HERE/"packed-host.npz")
for n in [HOST,WALL,"Collision-"+HOST,HOST+"-roof-finish"]:
    m=raw(local(a[n]))
    print(n)
    for y in [0.1,1,1.7,2.25,3,3.5,3.85,4.1]:
        hits=first(m,[[x,y+threshold,-.75] for x in np.arange(-2,2.8,.2)],[0,0,1])
        print(y,hits[:,2].round(2))
