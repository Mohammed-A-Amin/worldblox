"""Replay the South Hall feature registration and write the figure and its numeric receipt."""
import argparse
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('photos', type=Path, help='Directory containing the original east-a.jpg and east-b.jpg')
parser.add_argument('output', type=Path)
parser.add_argument('--font', type=Path, help='Optional TrueType or OpenType label font')
args=parser.parse_args()
project=Path(__file__).resolve().parents[2]
assets=args.output
assets.mkdir(parents=True,exist_ok=True)
records=project/'worldblox/data/facades'
controls=json.loads((records/'w24024509-controls.json').read_text())
rgb=[]
for label in [controls['primary'],controls['peer']]:
 f=args.photos/f'{label}.jpg'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==controls['images'][label]['sha256']
 im=Image.open(f).convert("RGB");im.thumbnail((1000,1000),Image.Resampling.LANCZOS);rgb.append(np.asarray(im))
sift=cv2.SIFT_create()
(kp0,d0),(kp1,d1)=[sift.detectAndCompute(cv2.cvtColor(i,cv2.COLOR_RGB2GRAY),None) for i in rgb]
pairs=cv2.BFMatcher().knnMatch(d0,d1,k=2)
good=[m for m,n in pairs if m.distance<0.70*n.distance]
primary=np.array([kp0[m.queryIdx].pt for m in good]);peer=np.array([kp1[m.trainIdx].pt for m in good])
H,ok=cv2.findHomography(primary,peer,cv2.RANSAC,3.0)
inlier=ok[:,0]!=0
mapped=cv2.perspectiveTransform(np.array([primary[inlier]],dtype=np.float64),H)[0]
errors=np.linalg.norm(mapped-peer[inlier],axis=1)
print('cv2',cv2.__version__,'SIFT keypoints',len(kp0),len(kp1),'candidates',len(good),'inliers',int(ok.sum()),'median/p90',np.quantile(errors,[.5,.9]),'width fraction',np.ptp(primary[inlier,0])/1000)
record=json.loads((records/'w24024509-observations.json').read_text())['registration']
assert len(good)==record['sift_matches'] and int(ok.sum())==record['sift_inliers']
assert round(float(np.median(errors)),3)==record['inlier_median_px'] and round(float(np.quantile(errors,.9)),3)==record['inlier_p90_px']
A,B=primary[inlier],peer[inlier]
# Six well-separated inliers display clearly at article width.
chosen=[int(np.argmin(np.linalg.norm(A-np.array([300.,280.]),axis=1)))]
while len(chosen)<6:
 dist=np.linalg.norm(A[:,None,:]-A[chosen][None,:,:],axis=2).min(axis=1)
 chosen.append(int(np.argmax(dist)))
w,h=rgb[0].shape[1],rgb[0].shape[0]
out=Image.new("RGB",(2*w+14,h),(18,18,21));off=w+14
for i,image in enumerate(rgb):
 im=ImageEnhance.Brightness(Image.fromarray(image)).enhance(.88)
 out.paste(im,(i*off,0))
draw=ImageDraw.Draw(out)
font=ImageFont.truetype(str(args.font),22) if args.font else ImageFont.load_default(size=22)
colors=['#52e7ff','#f2aeff','#ffe977','#9cf4a4','#ffac79','#acc5ff']
for i,(idx,c) in enumerate(zip(chosen,colors),1):
 for shift,point in ((0,A[idx]),(off,B[idx])):
  x,y=point;x+=shift
  draw.ellipse((x-9,y-9,x+9,y+9),outline='#121215',width=6)
  draw.ellipse((x-8,y-8,x+8,y+8),outline=c,width=4)
  draw.rounded_rectangle((x+10,y-25,x+34,y+1),radius=3,fill='#15171f',outline=c,width=2)
  draw.text((x+22,y-13),str(i),font=font,fill=c,anchor='mm')
out.thumbnail((1600,800))
out.save(assets/'south-hall-sift-pair.webp',quality=88)
audit={'source':'Daderot 2013, Wikimedia Commons, CC0','images':{k:{'page':v['source'],'sha256':v['sha256']} for k,v in controls['images'].items()},'method':'Team register_facade.py SIFT descriptor test, RANSAC and reprojection stages. Coordinates in pixels on the two 1000 px working images. H maps primary to peer.','replay_opencv':cv2.__version__,'ratio':0.70,'ransac_threshold_px':3.0,'primary_keypoints':len(kp0),'peer_keypoints':len(kp1),'candidates':len(good),'inliers':int(ok.sum()),'inlier_median_px':float(np.median(errors)),'inlier_p90_px':float(np.quantile(errors,.9)),'homography':H.tolist(),'marked_feature_pairs':[{'number':i+1,'primary_px':A[idx].tolist(),'peer_px':B[idx].tolist(),'predicted_peer_px':mapped[idx].tolist(),'reprojection_error_px':float(errors[idx])} for i,idx in enumerate(chosen)]}
(assets/'south-hall-registration.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Marked feature',audit['marked_feature_pairs'][0])
