"""Build the portable facade kit and its Studio-local mesh and texture files."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
import trimesh

SIZE = 256
SWATCHES = ["stone", "shadow", "wood", "bronze", "glass", "lightglass", "recess", "copper"]


def texture(base, seed, grain):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, grain, (SIZE, SIZE, 1))
    field = Image.fromarray(rng.integers(0, 255, (16, 16), dtype=np.uint8)).resize((SIZE,SIZE),Image.Resampling.BICUBIC)
    noise += (np.array(field)[:,:,None].astype(float)-128)*.036
    return Image.fromarray(np.clip(np.array(base) + noise, 0, 255).astype('uint8'))


def masonry(path, base, rows, seed, stagger=True):
    pic = texture(base, seed, 2.2)
    draw = ImageDraw.Draw(pic)
    rng=np.random.default_rng(seed)
    h,w = SIZE//rows,SIZE//2
    for row in range(rows):
        offset = (row%2)*(w//2) if stagger else 0
        for k in range(-1,3):
            x, y = k*w+offset,row*h
            # Tonal variation across individual units, while retaining the grain.
            delta = rng.integers(-7,8)
            left,right=max(0,x+2),min(SIZE,x+w)
            if left<right:
                patch=np.asarray(pic.crop((left,y+2,right,y+h))).astype(int)
                pic.paste(Image.fromarray(np.uint8(np.clip(patch+delta,0,255))),(left,y+2))
            draw.line((x,y,x+w,y),fill=tuple(int(v*.70) for v in base),width=2)
            draw.line((x,y,x,y+h),fill=tuple(int(v*.74) for v in base),width=2)
            draw.line((x+2,y+2,x+w-1,y+2),fill=tuple(min(255,int(v*1.06)) for v in base))
    pic.save(path)


def make_images(out):
    atlas=Image.new('RGB',(SIZE*4,SIZE*2))
    palette=[(215,194,159),(140,122,98),(123,77,49),(82,83,73),(43,66,76),(79,106,113),(55,53,46),(109,84,48)]
    for k,(name,color) in enumerate(zip(SWATCHES,palette,strict=True)):
        pic=texture(color,k+101,2)
        if name in ('glass','lightglass'):
            a=np.asarray(pic).astype(float)
            y,x=np.mgrid[:SIZE,:SIZE]
            sky=(1-y/SIZE)*.85 + .13*np.sin((x*.75+y)*.055)
            horizon=130+16*np.sin(x*.035)+7*np.sin(x*.064)
            sky-=.55*(y>horizon)
            a+=sky[:,:,None]*[39,49,53]
            pic=Image.fromarray(np.clip(a,0,255).astype(np.uint8))
        if name=='wood':
            d=ImageDraw.Draw(pic)
            for x in range(0,SIZE,18): d.line((x,0,x,SIZE),fill=(103,62,40))
        atlas.paste(pic,((k%4)*SIZE,(k//4)*SIZE))
    atlas.save(out/'joinery.png')
    for name,c,rows in [('Classical',(205,184,151),4),('Workshop',(160,105,77),8),
                        ('Gallery',(218,193,160),3),('StudentCenter',(188,174,153),4)]:
        masonry(out/(name+'.png'),c,rows,rows+len(name))


class Mesh:
    def __init__(self):
        self.vertices=[]
        self.normals=[]
        self.uv=[]
        self.faces=[]

    def quad(self,points,swatch):
        a,b,c,d=np.asarray(points,dtype=float)
        normal=np.cross(b-a,c-a)
        normal/=np.linalg.norm(normal)
        i=len(self.vertices)
        self.vertices.extend([a,b,c,d]); self.normals.extend([normal]*4)
        cell=SWATCHES.index(swatch)
        for u,v in ((.02,.98),(.98,.98),(.98,.02),(.02,.02)):
            self.uv.append(((cell%4+u)/4,(cell//4+v)/2))
        self.faces.extend([(i,i+1,i+2),(i,i+2,i+3)])

    def box(self,x,y,z,w,h,d,swatch):
        l,r=x-w/2,x+w/2
        b,t=y-h/2,y+h/2
        f,k=z-d/2,z+d/2
        self.quad([(r,b,f),(l,b,f),(l,t,f),(r,t,f)],swatch)
        self.quad([(l,b,k),(r,b,k),(r,t,k),(l,t,k)],swatch)
        self.quad([(r,b,k),(r,b,f),(r,t,f),(r,t,k)],swatch)
        self.quad([(l,b,f),(l,b,k),(l,t,k),(l,t,f)],swatch)
        self.quad([(l,t,k),(r,t,k),(r,t,f),(l,t,f)],swatch)
        self.quad([(l,b,f),(r,b,f),(r,b,k),(l,b,k)],swatch)

    def arch(self):
        for i in range(13):
            a,b=np.pi*i/13+.012,np.pi*(i+1)/13-.012
            def p(angle,r,z): return (r*np.cos(angle),2.12+r*np.sin(angle),z)
            radius=2.95 if i==6 else 2.78
            front=-.8 if i==6 else -.65
            self.quad([p(a,2.29,front),p(b,2.29,front),p(b,radius,front),p(a,radius,front)],'stone')
            self.quad([p(a,radius,front),p(b,radius,front),p(b,radius,0),p(a,radius,0)],'shadow')
            self.quad([p(a,2.29,0),p(b,2.29,0),p(b,2.29,front),p(a,2.29,front)],'shadow')
            if i==0 or i==12: continue
            # A fanlight with radial bronze glazing bars.
            self.quad([p(a,.04,-.26),p(a,2.3,-.26),p(b,2.3,-.26),p(b,.04,-.26)][::-1],'lightglass')
            if i%2==0:
                self.quad([p(a,.06,-.31),p(a,2.29,-.31),p(a+.03,2.29,-.31),p(a+.03,.06,-.31)][::-1],'bronze')

    def export(self,out,name):
        vertices=np.array(self.vertices)
        lo,hi=vertices.min(axis=0),vertices.max(axis=0)
        center=(lo+hi)/2
        vertices-=center
        with (out/(name+'.mesh')).open('wb') as f:
            f.write(b'version 2.00\n')
            f.write(struct.pack('<HBBII',12,36,12,len(vertices),len(self.faces)))
            for v,n,uv in zip(vertices,self.normals,self.uv,strict=True):
                f.write(struct.pack('<8f4b',*v,*n,*uv,0,0,0,0))
            for face in self.faces: f.write(struct.pack('<3I',*face))
        return {'center':center.tolist(),'size':(hi-lo).tolist(),'triangles':len(self.faces)}


def window(arched):
    m=Mesh()
    m.box(0,0,-.06,5.5,6.8,.20,'recess')
    h=5.2 if arched else 5.95
    mid=2.12-h/2 if arched else .02
    for i in range(3):
        for j in range(2):
            m.box((i-1)*1.49,mid+(j-.5)*h/2,-.19,1.40,h/2-.14,.12,
                  'lightglass' if (i+j)%3==0 else 'glass')
    for dx in (-2.32,2.32):
        m.box(dx,mid,-.32,.23,h+.18,.55,'bronze')
        m.box(dx*1.14,mid,-.23,.42,h+.34,.74,'stone')
    for dx in (-.745,.745): m.box(dx,mid,-.31,.14,h,.3,'bronze')
    m.box(0,mid,-.32,4.8,.17,.32,'bronze')
    m.box(0,mid+h/2,-.32,4.85,.21,.46,'bronze')
    m.box(0,-3.2,-.42,5.83,.32,1.05,'stone')
    m.box(0,-3.46,-.22,5.39,.21,.75,'shadow')
    if arched: m.arch()
    else:
        m.box(0,3.22,-.27,5.86,.48,.84,'stone')
        m.box(0,3.52,-.37,6.12,.17,.98,'stone')
    return m


def doorway():
    m=Mesh()
    m.box(0,.10,0,7.1,8.2,.18,'recess')
    for s in (-1,1):
        m.box(s*1.57,0,-.18,3.02,7.8,.3,'wood')
        for dx in (-.65,.65): m.box(s*1.57+dx,1.32,-.38,1.15,2.98,.16,'glass')
        m.box(s*1.57,-2,-.36,2.3,1.95,.15,'shadow')
        m.box(s*1.57,-2,-.47,2.05,1.70,.14,'wood')
        m.box(s*.38,-.55,-.54,.16,.98,.17,'copper')
        m.box(s*3.7,.18,-.36,.63,8.8,1.0,'stone')
        m.box(s*3.7,3.8,-.41,.9,.49,1.18,'stone')
    m.box(0,4.45,-.38,8.55,.92,1.22,'stone')
    m.box(0,5,-.52,9.05,.29,1.55,'stone')
    return m


def cornice():
    m=Mesh()
    for y,z,w,h,d in [(-.45,0,4,.25,.9),(-.18,-.1,4,.15,1.1),(.14,-.18,4,.30,1.3),(.42,-.26,4,.24,1.55)]:
        m.box(0,y,z,w,h,d,'stone' if y!=-.18 else 'shadow')
    for x in (-1.48,-.5,.5,1.48):m.box(x,-.40,-.43,.42,.4,.36,'stone')
    return m


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    out=parser.parse_args().output;out.mkdir(parents=True,exist_ok=True)
    make_images(out)
    meshes={'Sash':window(False),'Fanlight':window(True),'Entry':doorway(),'Cornice':cornice()}
    meta={name:m.export(out,name) for name,m in meshes.items()}
    (out/'kit.json').write_text(json.dumps(meta,indent=2))
    scene=trimesh.Scene()
    for i,(name,m) in enumerate(meshes.items()):
        uv=np.array(m.uv);uv[:,1]=1-uv[:,1]
        mat=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(out/'joinery.png'),metallicFactor=0,roughnessFactor=.78)
        geom=trimesh.Trimesh(vertices=np.array(m.vertices)*.28,faces=m.faces,vertex_normals=m.normals,
                             visual=trimesh.visual.texture.TextureVisuals(uv=uv,material=mat),process=False)
        transform=np.eye(4);transform[0,3]=i*3
        scene.add_geometry(geom,node_name=name,geom_name=name,transform=transform)
    scene.export(out/'Berkeley Facade Kit.glb')


if __name__=='__main__': main()
