"""Estimate one interior divider from registered window outlines and two street views."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks
from worldblox.export import write_json


def divider_candidates(image, corners):
    rect=np.float32([[0,0],[159,0],[159,127],[0,127]])
    H=cv2.getPerspectiveTransform(np.float32(corners),rect)
    patch=cv2.warpPerspective(image,H,(160,128))
    gray=cv2.GaussianBlur(patch.astype(np.float32),(5,1),1.1)
    delta=gray[18:108,3:]-gray[18:108,:-3]
    contrast=np.abs(np.median(delta,axis=0))
    peaks=find_peaks(contrast,distance=8,prominence=4)[0]
    # Ignore the locating frame and deep side reveals. Opposite edge signs
    # can occur with reflections, but the sign should persist along the member.
    peaks=[i for i in peaks if .20<(i+1.5)/159<.80 and contrast[i]>=12
           and np.mean(np.sign(delta[:,i])==np.sign(np.median(delta[:,i])))>.80]
    return [(float((i+1.5)/159),float(contrast[i])) for i in peaks]


def agree(first,second):
    matches=[(a+c)/2 for a,_ in first for c,_ in second if abs(a-c)<.045]
    return matches[0] if len(matches)==1 else None


def run(folder):
    controls=json.loads((folder/"window-check.json").read_bytes())
    detections=[]
    for frame,quad in zip(controls["frames"],controls["measured_px"]):
        image=cv2.imread(str(folder/"images"/(frame+".jpg")),0)
        detections.append(divider_candidates(image,quad))
    fitted=agree(*detections[:2])
    assert fitted is not None
    # Separate hand-read centerline on the 637 detail crop (3x displayed scale).
    endpoints=(np.array([[80,110],[97,299]])/3+[860,85])*3072/1080
    H=cv2.getPerspectiveTransform(np.float32(controls["measured_px"][2]),np.float32([[0,0],[1,0],[1,1],[0,1]]))
    reference=cv2.perspectiveTransform(endpoints.astype(float)[None],H)[0,:,0].mean()
    write_json(folder/"divider-check.json",dict(candidates=detections,divider_from_photo_left=fitted,
               held_manual_fraction=reference,errors_in_window_widths=[abs(.5-reference),abs(fitted-reference)],
               frame_ids=controls["frames"],inputs="manually registered outer corners; two views fit, third checks"))
    print(fitted,reference,detections)

if __name__=="__main__":run(Path(sys.argv[1]))
