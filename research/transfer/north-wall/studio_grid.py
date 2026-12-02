"""Register the upper window lattice across two frames from the same drive and test its lower rail."""
import json
from pathlib import Path
import cv2
import numpy as np

# Twice native resolution, relative to (2400,300) and (2750,0) in each 3072x1728 image.
# Each column is one consecutive upright. Rows are the upper glazing edge and transom.
panels={
    '332129043':dict(
        head=[[85,338],[119,296],[153,252],[189,204],[227,156]],
        transom=[[94,432],[128,392],[164,349],[202,305],[242,254]],
        lower=[[215,455],[254,414],[296,370]], lower_columns=[3,4,5],
        sill=[[267,529],[309,484],[352,438],[397,394],[440,352]],sill_columns=[4,5,6,7,8]),
    '332129045':dict(
        head=[[65,486],[137,404],[209,320],[283,226],[363,138]],
        transom=[[94,623],[166,539],[241,456],[320,365],[401,278]],
        lower=[[365,598],[454,510],[544,419]],lower_columns=[3,4,5],
        sill=[[401,775],[487,683],[579,590]],sill_columns=[3,4,5])}

def project(H,xy):
    return cv2.perspectiveTransform(np.array(xy,dtype=np.float64).reshape(-1,1,2),H)[:,0]

def fit(data):
    canonical=[(i,j) for j in [0,1] for i in range(5)]
    return cv2.findHomography(np.array(canonical,dtype=float),np.array(data['head']+data['transom'],dtype=float)/2,0)[0]

def run():
    hs={k:fit(v) for k,v in panels.items()}
    a,b=panels.values()
    h1,h2=hs.values()
    compare=h2@np.linalg.inv(h1)
    predict=project(compare,np.array(a['lower'])/2)
    reference=np.array(b['lower'])/2
    err=np.linalg.norm(predict-reference,axis=1)
    summary=dict(same_sequence=True,fit_description='ten manually marked upper grid intersections per image',heldout_lower_corner_errors_px=err.tolist(),panels={})
    shared=sorted(set(a['sill_columns'])&set(b['sill_columns']))
    wider=[]
    for d in (a,b):
        marks=d['head']+d['transom']+[d['sill'][d['sill_columns'].index(i)] for i in shared]
        wider.append(np.array(marks,dtype=float)/2)
    H=cv2.findHomography(*wider,0)[0]
    summary['wide_fit_heldout_errors_px']=np.linalg.norm(project(H,np.array(a['lower'])/2)-reference,axis=1).tolist()
    summary['wide_fit_sill_columns']=shared
    for k,d in panels.items():
        inv=np.linalg.inv(hs[k]); rail=project(inv,np.array(d['lower'])/2);sill=project(inv,np.array(d['sill'])/2)
        summary['panels'][k]=dict(rail_levels=rail[:,1].tolist(),sill_levels=sill[:,1].tolist(),
             rail_column_errors=(rail[:,0]-d['lower_columns']).tolist(),sill_column_errors=(sill[:,0]-d['sill_columns']).tolist())
    return summary

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
