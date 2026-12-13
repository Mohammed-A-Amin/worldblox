from prep import *
# Reference approximate plane normal from three independently triangulated vertices.
a=cam.triangulate(seed['LF']);b=cam.triangulate(seed['RF']);c=cam.triangulate(seed['LO'])
normal=np.cross(b-a,c-a);normal/=np.linalg.norm(normal)
def hit(frame,xy):
 r=cam.ray(frame,xy);C=cam.C[frame]; return C+r*((a-C)@normal)/(r@normal)
def frame_file(i):
 n=f'frame_{i:05d}.jpeg'
 for root in [OUT/'full',Path('build/giannini-views/images'),Path('build/giannini-views/images_2'),OUT]:
  f=root/n
  if f.is_file():return f
def full(n):
 im=Image.open(frame_file(n));return im if im.size==(3008,2000) else im.resize((3008,2000))
seedX={'low_left_front':a,'low_right_front':b,'low_left_outer':c,'low_right_outer':cam.triangulate(seed['RO']),
'left_rear':hit(157,scaled(344,508)),'right_rear':hit(316,scaled(413,493))}
# Upper boundary construction clicks from close-view geometry, paired with a front-on view to identify same-tier bends.
def panel(points,fs,size=160,name='',overlays=False):
 for key,x in points.items():
  sheet=Image.new('RGB',( (size+8)*min(len(fs),5), (size+34)*((len(fs)+4)//5)),'white');d=ImageDraw.Draw(sheet)
  for j,i in enumerate(fs):
   im=full(i); pred=np.round(cam.project(i,x)).astype(int); xx=j%5*(size+8);yy=j//5*(size+34)
   start=pred-size//2;crop=im.crop((*start,*(start+size)));sheet.paste(crop,(xx,yy))
   d.text((xx,yy+size+2),f'{i}: x{start[0]}, y{start[1]}',fill='black')
   if overlays:
    d.ellipse((xx+size/2-10,yy+size/2-10,xx+size/2+10,yy+size/2+10),outline='red')
  sheet.save(OUT/f'{name}{key}.jpg')
if __name__=='__main__':
 panel(seedX,[157,188,193,230,232,238,316],170)
