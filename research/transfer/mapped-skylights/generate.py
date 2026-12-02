"""Fit low-complexity skylights inside positively mapped outlines."""
import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.optimize import least_squares

from observe import outlines,lattice
from worldblox.mapdata import _draped


class Profile:
    def __init__(self, poly, xy, elevations, flat):
        corners=np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
        self.center=corners.mean(axis=0)
        sides=corners[1:3]-corners[:2]
        self.half=np.linalg.norm(sides,axis=1)/2
        self.axes=sides/(2*self.half[:,None])
        self.shape='plane'
        self.fit=np.zeros(4)
        uv=self.uv(xy)
        self.samples=len(xy)
        # Alternate 2 m blocks so competing shapes predict samples outside their fitting block.
        block=(np.floor(xy[:,0]/2)+np.floor(xy[:,1]/2)).astype(int)%2
        candidates=[]
        for model in ('plane','hip','gable_u','gable_v'):
            if model!='plane' and (flat or min(np.bincount(block,minlength=2))<5):
                continue
            matrix=self.design(uv,model)
            def estimate(mask):
                A=matrix[mask];y=elevations[mask]
                initial=np.zeros(A.shape[1]);initial[0]=np.median(y)
                return least_squares(lambda v:A@v-y,initial,loss='soft_l1',f_scale=.12).x
            errors=[]
            for fold in (0,1):
                if min(np.sum(block==fold),np.sum(block!=fold))<matrix.shape[1]:
                    continue
                coef=estimate(block!=fold)
                errors.extend(abs(matrix[block==fold]@coef-elevations[block==fold]))
            coef=estimate(np.ones(len(xy),dtype=bool))
            if model!='plane' and not .10<=coef[-1]<=3:
                continue
            score=np.mean(errors) if errors else np.inf
            candidates.append((score+(.04 if model!='plane' else 0),model,coef))
        _,self.shape,self.fit=min(candidates,key=lambda v:v[0])
        # Eight sectors of the oriented bounding rectangle make each gable or hip piece planar.
        rays=np.array([[-1,-1],[-1,0],[-1,1],[0,1],[1,1],[1,0],[1,-1],[0,-1]])*1.01
        ring=(rays*self.half)@self.axes+self.center
        self.polygons=shapely.STRtree([Polygon([self.center,a,b]) for a,b in zip(ring,np.roll(ring,-1,axis=0))])

    def uv(self,xy):
        return ((xy-self.center)@self.axes.T)/self.half

    def design(self,uv,model):
        A=np.column_stack((np.ones(len(uv)),uv))
        if model=='plane':
            return A
        slope=np.max(abs(uv),axis=1) if model=='hip' else abs(uv[:,0 if model=='gable_u' else 1])
        return np.column_stack((A,1-slope))

    def height(self,xy):
        return self.design(self.uv(xy),self.shape)@self.fit


def skylight_builder(grid,sources,survey,original,flat=False):
    candidates=[]
    for fid,poly,tags in outlines(grid,sources):
        if 'fixme' in tags:
            continue
        xy=lattice(poly.buffer(-.35))
        if not len(xy):
            continue
        heights=survey.surface(*xy.T);good=np.isfinite(heights)
        if good.sum()<5:
            continue
        profile=Profile(poly,xy[good],heights[good],flat)
        candidates.append((fid,poly,profile))
    survey.provenance["mapped_skylights"]=[dict(way=fid,profile=q.shape,samples=q.samples,
        frame_width_estimate_m=.09) for fid,p,q in candidates]
    def emit(scenery,tile,terrain_survey,heights):
        made=original(scenery,tile,terrain_survey,heights)
        for fid,poly,profile in candidates:
            area=poly.intersection(tile)
            if area.area<.001:
                continue
            body=_draped(area,survey,0,terrain=profile,thickness=.1)
            if body is None:
                continue
            n=len(body.vertices)//2
            floor=survey.ground(*body.vertices[:n][:,[0,2]].T)-.12
            body.vertices[n:,1]=np.minimum(floor,body.vertices[:n,1]-.1)
            color=np.tile([125,122,115,255],(len(body.faces),1))
            color[body.face_normals[:,1]>.3]=[97,124,133,255]
            body.visual.face_colors=color
            made.append((f"skylight{fid}",body))
            perimeter=poly.difference(poly.buffer(-.09,join_style="mitre")).intersection(tile)
            frame=_draped(perimeter,survey,.035,terrain=profile,thickness=.04)
            if frame is not None:
                frame.visual.vertex_colors=[86,88,87,255]
                made.append((f"skylightframe{fid}",frame))
        return made
    return emit
