"""Original physical-scale facade materials shared across regional assets."""

from functools import lru_cache

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .architectural_facade import COLORS


PERIOD_M = {"brick":(1.0,.62), "stone":(2.4,1.48), "concrete":(1.5,1.5),
            "stucco":(1.4,1.4), "metal":(1.2,1.2), "wood":(1.2,1.2), "glass":(2.,2.),
            "cut_stone":(1.6,1.6), "display_glass":(2.4,3.), "display_glass_warm":(2.4,3.),
            "granite":(2.4,1.5), "russet_brick":(1.0,.62), "sand_brick":(1.0,.62),
            "cedar":(2.2,.72), "sage_siding":(2.2,.72), "cream_siding":(2.2,.72),
            "clay_tile":(1.0,1.25), "slate_roof":(1.48,1.0), "membrane_roof":(3.,3.)}
ROOF_ROLES = {"clay_tile", "slate_roof", "membrane_roof"}
SIZE=192


def wall_role(tags, family=""):
    source=tags.get("building:material", "").casefold()
    if source in {"brick","concrete","stone","wood","stucco","metal","glass"}:
        return source
    if family in {"classical_masonry","arched_masonry"}:
        return "stone"
    if family=="street_retail" or tags.get("building") in {"retail","commercial"}:
        return "brick"
    if family in {"concrete_fins","modern_grid"} or tags.get("building") in {"industrial","warehouse"}:
        return "concrete"
    return "stucco"


def authored_wall_role(tags, family, variant):
    tagged = tags.get("building:material", "").casefold()
    if tagged in {"granite","limestone","sandstone"}:
        return "granite" if tagged=="granite" else "stone"
    if tagged == "brick":
        return ("russet_brick","brick","sand_brick")[variant%3]
    if tagged in {"stone","concrete","wood","stucco","metal","glass"}:
        return tagged
    if family in {"classical_masonry","arched_masonry"}:
        return ("granite","stone")[variant%2]
    if family in {"street_retail","brick_residential"}:
        return ("russet_brick","sand_brick","brick")[variant%3]
    if family in {"wood_residential","residential_bays"}:
        return ("sage_siding","cream_siding","cedar","stucco")[variant%4]
    return wall_role(tags,family)


def authored_roof_role(tags, family, sloped, variant):
    material = tags.get("roof:material", "").casefold()
    if material in {"tile","roof_tiles","clay","terracotta"}:
        return "clay_tile"
    if material in {"slate","shingle","metal"}:
        return "slate_roof"
    if sloped and family in {"classical_masonry","arched_masonry"}:
        return "clay_tile"
    if sloped and family in {"brick_residential","wood_residential","residential_bays"}:
        return "clay_tile" if variant%4==0 else "slate_roof"
    return "membrane_roof"


@lru_cache(maxsize=len(COLORS)*2)
def physical_material(role, facade_detail=False):
    index=list(COLORS).index(role)
    rng=np.random.default_rng(8317+index)
    y,x=np.indices((SIZE,SIZE))
    grain=rng.standard_normal((SIZE,SIZE))
    height=grain*.012
    color=np.array(COLORS[role][:3],dtype=float)+grain[:,:,None]*1.75
    roughness=np.full((SIZE,SIZE),.76)
    if role in {"stone","granite","brick","russet_brick","sand_brick"}:
        is_brick=role in {"brick","russet_brick","sand_brick"}
        nwide,nhigh=(4,8) if is_brick else (3,4)
        xx=(x/SIZE*nwide + (np.floor(y/SIZE*nhigh)%2)*.5)%1
        yy=(y/SIZE*nhigh)%1
        if facade_detail:
            # A restrained mortar line, low-frequency variation and fine aggregate at the stone face.
            warp = np.sin(2*np.pi*x/SIZE*3)*np.cos(2*np.pi*y/SIZE*2)*.007
            sx,sy=np.minimum(xx,1-xx)+warp,np.minimum(yy,1-yy)-warp
            joints=(sx<.018)|(sy<.033)
            edge=np.clip(np.minimum(sx/.045,sy/.065),0,1)
            weather=3.9*np.sin(2*np.pi*(x/SIZE+2*y/SIZE)) + 2.4*np.cos(2*np.pi*(3*x/SIZE-y/SIZE))
            color += (weather + 3*(edge-1))[:,:,None]
        else:
            joints=(np.minimum(xx,1-xx)<.024)|(np.minimum(yy,1-yy)<.042)
        tonal=rng.uniform(-8 if facade_detail else -7,8 if facade_detail else 7,(nhigh,nwide))
        bx=np.floor(x/SIZE*nwide+(np.floor(y/SIZE*nhigh)%2)*.5).astype(int)%nwide
        by=np.floor(y/SIZE*nhigh).astype(int)%nhigh
        color+=tonal[by,bx,None]
        if facade_detail:
            mortar=np.array([148,131,116] if is_brick else [163,156,144])
            color[joints]=mortar+grain[joints,None]*2.4
        else:
            color[joints]=np.array([139,126,113] if is_brick else [160,154,142])
        roughness[joints]=.89
        height-=joints*(.18 if is_brick else .10)
    elif role=="concrete":
        # A fine cast surface and an occasional small form-tie mark.
        seams=(x<1)|(y<1)
        holes=((x-SIZE*.19)**2+(y-SIZE*.22)**2)<5
        color[seams]-=13
        color[holes]-=22
        height[seams|holes]-=.11
    elif role=="wood":
        grain_lines=np.sin(x*.39+np.sin(y*.038)*.7)+np.sin(x*.17+y*.017)
        color+=grain_lines[:,:,None]*3.2
        height+=grain_lines*.018
    elif role in {"cedar","sage_siding","cream_siding"}:
        row = (4*y/SIZE)%1
        grain_lines = np.sin(y*1.13+np.sin(x*.041)*.8)
        color += (grain_lines*1.6 + 3*row - 22*(row<.065))[:,:,None]
        height += row*.11-.10*(row<.065)
    elif role=="clay_tile":
        channels=(5*x/SIZE)%1
        courses=(4*y/SIZE)%1
        curved=np.cos(np.pi*2*channels)
        color+=(curved*10 - 21*(courses<.07) + 4*np.sin(5*x/SIZE*3.8))[:,:,None]
        height+=curved*.14 - .11*(courses<.07)
    elif role in {"membrane_roof","slate_roof"}:
        divisions = 2 if role=="membrane_roof" else 7
        course=(divisions*y/SIZE)%1
        column=(divisions*x/SIZE+.5*(np.floor(divisions*y/SIZE)%2))%1
        seams=(course<.05) | (column<.032)
        color+=((np.cos(course*np.pi)*3)-11*seams)[:,:,None]
        height-=seams*.083
    elif role in {"glass", "display_glass", "display_glass_warm"}:
        amplitude = 2.0 if role == "glass" else 9.0
        blend=np.cos(np.pi*2*y/SIZE)*amplitude
        color+=blend[:,:,None]
        height[:]=0
        roughness[:]=.29
    elif role=="metal":
        roughness[:]=.50
    dx=(np.roll(height,1,1)-np.roll(height,-1,1))*1.3
    dy=(np.roll(height,-1,0)-np.roll(height,1,0))*1.3
    normal=np.dstack((dx,dy,np.ones_like(dx)))
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    maps=np.dstack((np.ones_like(roughness),roughness,np.full_like(roughness,.22 if role=="metal" else 0.)))
    image=lambda data: Image.fromarray(np.rint(np.clip(data,0,255)).astype("uint8"))
    return PBRMaterial(
        name=f"worldblox-{role}-{PERIOD_M[role]}"+("-detail" if facade_detail else ""),baseColorTexture=image(color),
        normalTexture=image((normal+1)*127.5),metallicRoughnessTexture=image(maps*255),
        roughnessFactor=1.,metallicFactor=1.,doubleSided=True,
    )


def metric_uv(mesh, role, *, facade_detail=False):
    """Duplicate corners for UV seams while keeping every world-space triangle."""
    triangles=mesh.triangles
    normals=mesh.face_normals
    u=np.column_stack((-normals[:,2],np.zeros(len(normals)),normals[:,0]))
    lengths=np.linalg.norm(u,axis=1)
    u[lengths<1e-8]=(1,0,0)
    u[lengths>=1e-8]/=lengths[lengths>=1e-8,None]
    pts=triangles.reshape(-1,3)
    uu=(triangles*np.repeat(u[:,None,:],3,axis=1)).sum(axis=2)
    vv=triangles[:,:,1].copy()
    horizontal=np.abs(normals[:,1])>.9
    vv[horizontal]=triangles[horizontal,:,2]
    if role in ROOF_ROLES:
        fall=normals[:,[0,2]].copy()
        slope=np.linalg.norm(fall,axis=1)
        sloped=slope>.12
        fall[~sloped]=(0,1)
        fall[sloped]/=slope[sloped,None]
        across=np.column_stack((fall[:,1],-fall[:,0]))
        horizontal_points=triangles[:,:,[0,2]]
        uu=np.einsum("ijk,ik->ij",horizontal_points,across)
        vv=np.einsum("ijk,ik->ij",horizontal_points,fall)/np.maximum(normals[:,1,None],.30)
    uv=np.column_stack((uu.ravel(),vv.ravel()))/PERIOD_M[role]
    result=trimesh.Trimesh(vertices=pts,faces=np.arange(len(pts)).reshape(-1,3),process=False)
    result.visual=TextureVisuals(uv=uv,material=physical_material(role,facade_detail))
    return result


@lru_cache(maxsize=4)
def revised_joinery_maps(material):
    """Keep the existing joinery UVs and replace the repeating painted sky reflections."""
    original=material.baseColorTexture.convert("RGB")
    pixels=np.array(original)
    h,w=pixels.shape[:2]
    roughness=np.full((h,w,3),255,dtype=np.uint8)
    roughness[:,:,1]=196
    roughness[:,:,2]=0
    for column,color in enumerate(((78,100,110),(106,116,115))):
        area=(slice(h//2,h),slice(column*w//4,(column+1)*w//4))
        y,x=np.indices(pixels[area].shape[:2])
        glass=np.asarray(color)+((y/y.shape[0]-.5)*9 + np.cos(x*.02))[:,:,None]
        pixels[area]=np.clip(glass,0,255).astype(np.uint8)
        roughness[area+(1,)]=91+(column*21)
    return PBRMaterial(name="worldblox-joinery",baseColorTexture=Image.fromarray(pixels),
                       metallicRoughnessTexture=Image.fromarray(roughness),roughnessFactor=1,
                       metallicFactor=1,doubleSided=material.doubleSided)


def refined_kit(kits):
    result={}
    for name,mesh in kits.items():
        copy=mesh.copy()
        copy.visual.material=revised_joinery_maps(mesh.visual.material)
        result[name]=copy
    return result
