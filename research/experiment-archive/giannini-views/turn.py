from pathlib import Path
import cv2,json,numpy as np
from PIL import Image
P=Path('build/giannini-views')
j=json.loads(Path('research/berkeley/giannini-views/construction.json').read_text())
basis=np.array(j['world_axes']);o=np.array(j['world_origin'])
yy,xx=np.mgrid[:520,:920];u=(xx-460)*.05;d=(yy-60)*.05
xz=(o+u[:,:,None]*basis[0]+d[:,:,None]*basis[2])[:,:,[0,2]];mapx=((xz[:,:,0]-405)/.075-.5).astype('float32');mapy=((xz[:,:,1]-203)/.075-.5).astype('float32')
for name in ['aerial','source','cloud']:
 a=cv2.imread(str(P/f'geo-{name}.jpg'))
 im=cv2.remap(a,mapx,mapy,cv2.INTER_LINEAR)
 if name=='aerial':
  lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);lab[:,:,0]=cv2.createCLAHE(3.,(8,8)).apply(lab[:,:,0]);im=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
 cv2.imwrite(str(P/f'turn-{name}.jpg'),im)
