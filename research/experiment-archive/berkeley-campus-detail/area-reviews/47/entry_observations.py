from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
SOURCE=BASE/"area-reviews/39/birge-access.jpg"
OBS=Path('build/wall-observability/edges.json')
EDGE_ID="w24024501-e0005"


def local(points,edge):
    xy = points[:,:2] - edge["start"]
    return np.c_[xy@edge["axis"],points[:,2],xy@edge["outward"]]


def homography(src,dst):
    table=[]
    for (x,y),(u,v) in zip(src,dst,strict=True):
        table.append([x,y,1,0,0,0,-x*u,-y*u])
        table.append([0,0,0,x,y,1,-x*v,-y*v])
    return np.r_[np.linalg.solve(np.asarray(table),dst.ravel()),1].reshape(3,3)


def from_image(pts,mapping):
    linear=np.c_[pts,np.ones(len(pts))]@mapping.T
    return (linear[:,:2]/linear[:,2,None]).tolist()


def main():
    lookup=json.loads(OBS.read_text())["features"]
    edges = [lookup[key] for key in ("w24024501-e0003","w24024501-e0004","w24024501-e0005","w24024501-e0001")]
    edge=edges[2]
    west,northwest,northeast = [one["start"] for one in edges[:2]] + [edges[3]["start"]]
    southeast = np.asarray(edges[3]["start"])+edges[3]["length_m"]*np.asarray(edges[3]["axis"])
    map_corners=np.array([northwest,northeast,southeast,west])
    corners=np.array([[158,700],[159,228],[520,228],[520,700]])
    design=np.c_[corners,np.ones(4)]
    registration=np.linalg.lstsq(design,map_corners,rcond=None)[0]
    nominal_50ft_px=190.5
    p_opening=np.array([[159,371],[159,375.5],[159,401],[159,405]])
    q_opening=np.c_[p_opening,np.ones(4)]@registration
    mapped=local(np.c_[q_opening,np.zeros(4)],edge)
    holdout=np.asarray(lookup["w24024501-e0002"]["start"])
    assert np.linalg.norm(holdout-southeast)<.0001

    picture_frame=np.array([[245,39],[635,29],[650,486],[246,507]])
    unit_frame=np.array([[0,0],[1,0],[1,1],[0,1]])
    rectify=homography(picture_frame,unit_frame)
    panels={
        "header_center": [[247,168],[639,158]],
        "door_leaf_left": [[329,171],[453,170],[457,496],[330,500]],
        "door_leaf_right": [[453,170],[566,165],[576,492],[457,496]],
        "glass_right_sidelight": [[566,171],[638,166],[649,485],[576,489]],
        "glass_left_sidelight": [[249,174],[329,172],[330,500],[250,507]],
        "transom_mullion_left": [[325,38],[326,168]],
        "transom_mullion_right": [[562,30],[565,162]],
        "door_top_glazing_lower_edge": [[343,338],[544,334]],
    }
    transparent={
        "frame_corners_px":picture_frame.tolist(),
        "observations_px":panels,
        "normalized_observations":{name:from_image(pts,rectify) for name,pts in panels.items()},
        "photo_coordinate_convention":"Unit square measured in the glazed door-frame plane, x image-right and y downward. The nearest wall and metal support posts lie on different planes.",
        "partial_adjacent_window_px":[[975,94],[1051,94],[1058,315],[979,324]],
    }
    output={"plan":{"page":26,"printed":"II 2.4","scale_50ft_px":nominal_50ft_px,
            "registered_corners_east_south_m":map_corners.tolist(),
            "corner_residuals_m":np.linalg.norm(design@registration-map_corners,axis=1).tolist(),
            "opening_y_pixels_outer_top_inner_top_inner_bottom_outer_bottom":p_opening[:,1].tolist(),
            "aperture_mapped_station_depth_m":mapped[:,[0,2]].tolist(),
            "historic_inner_width_m_from_scale_bar":float((401-375.5)*15.24/nominal_50ft_px),
            "historic_outer_width_m_from_scale_bar":float((405-371)*15.24/nominal_50ft_px)},
            "wall":EDGE_ID,"rectified_source":transparent,"survey":{}}
    image=Image.new('RGB',(1390,1100),'#f8f8f4')
    draw=ImageDraw.Draw(image)
    for i,label in enumerate(("primary","heldout")):
        points=np.load(HERE/f"{label}-birge-north.npz")["points"]
        sections=local(points,edge)
        s,y,d=sections.T
        # Restrict to the under-bridge ground apron and compare epochs.
        ground=(s>.5)&(s<2.9)&(d>=0.04)&(d<1.5)&(y>98.0)&(y<98.8)
        near=(s>.3)&(s<3.12)&(d>=-.6)&(d<.25)&(y>98.7)&(y<102.1)
        shell=(s>-3.0)&(s<4.8)&(d>=-.8)&(d<1.8)&(y>98)&(y<104)
        print(label,"ground:",ground.sum(),np.quantile(y[ground],[.1,.5,.9]) if ground.any() else [],"wall points",near.sum())
        output["survey"][label]=dict(approach_ground_points=int(ground.sum()),
            ground_q10_med_q90_m=np.quantile(y[ground],[.1,.5,.9]).tolist() if ground.any() else [],
            near_wall_returns_in_opening_span=int(near.sum()))
        off=550*i
        pos=lambda s,y: (int(60+(s+5)*105),int(off+490-(y-98)*67))
        draw.text((18,off+10),label+" survey",fill="#222225")
        for sta in np.arange(-5,12,1):
            x,top=pos(sta,104.6)
            _,bottom=pos(sta,97.9)
            draw.line((x,top,x,bottom),fill="#e1e1df" if sta else "#a8867a")
            draw.text((x,bottom+6),str(sta),fill="#313c41")
        for level in range(98,105):
            left,h=pos(-5,level)
            right,_=pos(11,level)
            draw.line((left,h,right,h),fill="#e1e1df")
            draw.text((15,h),str(level),fill="#313c41")
        for off0,off1,tint in [(-2,-.75,"#213062"),(-.75,-.30,"#492880"),(-.30,.15,"#1e8c8c"),(.15,1.0,"#ab6a58"),(1.0,2.0,"#ccae82")]:
            mask=(d>off0)&(d<off1)&(s>-5)&(s<12)&(y>97.85)&(y<104.85)
            for ss,yy in zip(s[mask],y[mask],strict=True):
                xy=pos(ss,yy)
                draw.ellipse((xy[0]-1,xy[1]-1,xy[0]+1,xy[1]+1),fill=tint)
        for sta in np.sort(mapped[:,0])[[0,-1]]:
            x,top=pos(sta,102.7)
            _,bottom=pos(sta,98.3)
            draw.line((x,top,x,bottom),fill="#bf4627",width=2)
    image.save(HERE/"birge-local-survey.png")
    (HERE/"north-entry-observations.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output["plan"],indent=2))


if __name__=="__main__":
    main()
