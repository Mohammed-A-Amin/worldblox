from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
base='https://twbta.com/wp-content/gallery/c-v-starr-east-asian-library-full/'
names=['UCB-D-LEVEL-2-PLAN-04.jpg','UCB-D-LEVEL-3-PLAN.jpg','UCB-D-LEVEL-4-PLAN.jpg','UCB-D-SECTION.jpg','UCB-E-15-MM0857-02.jpg','UCB-E-19-MM0857-10.jpg','UCB-E-NL-451.005.jpg','UCB-E-NL-451.008.jpg','UCB-E-NL-451.069.jpg']
with ThreadPoolExecutor(max_workers=4) as pool:
 list(pool.map(lambda n:subprocess.run(['curl','-fsSL','--max-time','12',base+n,'-o',str(here/n)],check=True) if not (here/n).exists() else None,names))
sheet=Image.new('RGB',(1450,1080),'white'); pen=ImageDraw.Draw(sheet)
for i,n in enumerate(names):
 im=Image.open(here/n); print(n,im.size);im.thumbnail((475,330)); x=i%3*480;y=i//3*360;sheet.paste(im,(x,y));pen.text((x,y+335),n,fill='black')
sheet.save(here/'architect-contact.jpg')
