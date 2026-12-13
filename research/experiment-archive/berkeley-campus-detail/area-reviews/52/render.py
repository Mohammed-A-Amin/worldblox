"""Small CPU ray-traced view of the actual repacked triangles."""
from candidate import *
from PIL import Image

source=decode(HERE/"Stephens Hall north arch.rbxlx",lambda n:True)
keys=list(source)
colors={"brick-floor":"brick_floor","interpretive-backing":"backing","wall-with-opening":"wall","soffit":"soffit","spandrel-backing":"wall"}
triangles=np.concatenate([local(source[k]) for k in keys])
tints=np.concatenate([np.tile(APPEARANCE[colors.get(k,"molding")][:3],(len(source[k]),1)) for k in keys])
mesh=trimesh.Trimesh(triangles.reshape(-1,3),np.arange(triangles.size//3).reshape(-1,3),process=False)
eye=np.array([-.25,102.84,-6.35])
look=np.array([CENTER,103.31,0])-eye
look/=np.linalg.norm(look)
right=np.cross([0,1,0],look)
right/=np.linalg.norm(right)
up=np.cross(look,right)
h,w=100,124
xs,ys=np.meshgrid(np.linspace(-.62,.62,w),np.linspace(.50,-.50,h))
directions=look+xs.ravel()[:,None]*right+ys.ravel()[:,None]*up
pixels=np.tile([201,219,230],(h*w,1)).astype(np.uint8)
for begin in range(0,h*w,1400):
    direction=directions[begin:begin+1400]
    hit,rays,faces=mesh.ray.intersects_location(np.tile(eye,(len(direction),1)),direction,multiple_hits=False)
    normals=mesh.face_normals[faces]
    shadow=.55+.37*np.abs(normals@np.array([-.30,.45,-.843]))
    shadow*=np.clip(1.0-0.09*np.maximum(0,np.asarray(hit).reshape(-1,3)[:,2]),.61,1)
    pixels[begin+rays]=(tints[faces]*shadow[:,None]).round().astype(np.uint8)
Image.fromarray(pixels.reshape(h,w,3)).resize((616,500),Image.Resampling.LANCZOS).save(HERE/"native-preview.png")
