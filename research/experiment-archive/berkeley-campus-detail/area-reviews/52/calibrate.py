from native import *

# 1450 px PDFKit render of the archived second-floor plan, PDF page 56.
# The 0 and 50 ft ticks on the companion third-floor scale bar are at x=916/1101.
scale=15.24/185
width=(479-426)*scale
span=(628-482)*scale
mapped_span=np.linalg.norm(np.array([844.0156563399437,416.87145726227965])-
                           [832.533587356412,420.2900740370433])
p=np.load(HERE/"2021-survey.npz")["points"]
q=local(p[:,[0,2,1]]-ORIGIN)
# Select the narrow, spatially continuous low return band directly ahead of the
# portal. EPT ground labels do not cover this elevated surface.
control=(abs(q[:,0]-.32)<1.1)&(q[:,2]>=-3)&(q[:,2]<-.3)&(q[:,1]>=101.0)&(q[:,1]<=101.35)
threshold=float(np.median(q[control,1]))
p18=np.load(HERE/"2018-survey.npz")["points"]
q18=local(p18[:,[0,2,1]]-ORIGIN)
holdout=(abs(q18[:,0]-.32)<1.6)&(q18[:,2]>=-3.4)&(q18[:,2]<-.3)&(q18[:,1]>=101.0)&(q18[:,1]<=101.35)
# The right spring is partly hidden by a branch. The photo provides shape ratios.
image=np.array([[488,442],[748,425],[734,267],[468,313]])
plane=np.array([[0,0],[width,0],[width,2.20],[0,2.20]])
def homography(src,dst):
    rows=[]
    for (x,y),(u,v) in zip(src,dst,strict=True):
        rows.extend([[x,y,1,0,0,0,-x*u,-y*u],[0,0,0,x,y,1,-x*v,-y*v]])
    return np.r_[np.linalg.solve(rows,dst.ravel()),1].reshape(3,3)
def transform(points,H):
    points=np.c_[points,np.ones(len(points))]@H.T
    return points[:,:2]/points[:,2,None]
H=homography(image,plane)
crown=transform([[601,179]],H)[0]
curve_px=np.array([[476,288],[488,257],[512,220],[549,193],[575,182],[631,180],[666,191],[693,210],[716,235]])
curve=transform(curve_px,H)
ground_support={}
for year in ("2021","2018"):
    pts=np.load(HERE/(year+"-ground-class2.npz"))["points"]
    xyz=local(pts[:,[0,2,1]]-ORIGIN)
    near=xyz[(abs(xyz[:,0]-.32)<1.6)&(xyz[:,2]>=-3.4)&(xyz[:,2]<-.3)]
    outer=xyz[(abs(xyz[:,0]-.32)<1.6)&(xyz[:,2]<-3.4)]
    ground_support[year]={"near_approach_class2_count":len(near),
                          "farther_than_3_4_m_class2_count":len(outer),
                          "farther_class2_median_elevation_m":float(np.median(outer[:,1]))}

if __name__=="__main__":
    print("plan width",width,"threshold",threshold,"near 2021 returns",int(control.sum()))
    print("2018 return heights",q18[holdout,1],"ground labels",ground_support)
