"""Plot the walked edge in the courtyard coordinate frame and its registration uncertainty."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon

here=Path(__file__).resolve().parent
report=json.loads((here/'navigator-grade.json').read_bytes())
edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
corners=np.array([edges[f'r18934-e00{i}']['start'] for i in (30,29,28,31)])
ref=corners.min(axis=0)
fig,ax=plt.subplots(figsize=(6.7,5.7),layout='constrained')
ax.fill(*(corners-ref).T,color='#edf1ef',ec='#40494e',lw=2,label='Mapped courtyard')
for row in report['leave_one_hall_out'].values():
    points=np.array([v['xy'] for v in row['route_crossings']])-ref
    ax.scatter(*points.T,facecolor='none',edgecolor='#c26832',s=85)
xy=np.array([v['xy'] for v in report['all']['route_crossings']])-ref
ax.plot(*xy.T,'--',color='#2f658a',label='Registered walk segment')
ax.scatter(*xy.T,color='#2f658a',s=35,label='Segment crosses wall')
ax.scatter([],[],facecolor='none',edgecolor='#c26832',s=85,label='One corridor omitted from fit')
p=np.array(report['all']['hall_position_m'])-ref
ax.scatter(*p,marker='x',color='#672d5e',s=70,label='Recorded courtyard label')
ax.invert_yaxis();ax.set_aspect('equal');ax.set_xlabel('East (m)');ax.set_ylabel('South (m)');ax.set_title('Dwinelle courtyard access evidence')
ax.legend(loc='upper left',bbox_to_anchor=(0,-.15),ncols=2,fontsize=8,frameon=False)
fig.savefig('build/berkeley-courtyard-check/navigator-crossings.png',dpi=150)
