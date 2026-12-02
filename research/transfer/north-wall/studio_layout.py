"""Use stereo spacing for the four measured bays and a provisional roof-edge anchor."""
import json
from pathlib import Path
import numpy as np
from casement import build

def run():
    folder=Path(__file__).resolve().parent
    stereo=json.loads((folder/'triangulated.json').read_bytes())
    layout=json.loads((folder/'studio-grid.json').read_bytes())['panels']
    bays=np.array(stereo['upper_bay_widths_m'])
    top_row=np.median(stereo['upper_row_heights_m'])
    sill=np.median([np.median(v['sill_levels']) for v in layout.values()])
    rail=np.median([np.median(v['rail_levels']) for v in layout.values()])
    width=bays.sum();height=sill*top_row
    # Metric attachment is provisional. Upper head-to-eave clearance is assumed.
    panel=dict(width=width,height=height,center_station=23.75-width/2,head=108.7-.2,
               uprights=(.5-np.r_[0,np.cumsum(bays)]/width).tolist(),rails=[0,1-rail/sill,1-1/sill,1],
               basis='Four stereo intervals, provisional eastern jamb at end of survey roof step')
    config=folder/'studio-layout.json'
    config.write_text(json.dumps(panel,indent=2))
    build(Path('build/roof-sections-foundation-w24025048'),Path('build/berkeley-rooftop-pool-regeneration/manifest.json'),
          Path('build/north-gate-wall/profile.json'),config,Path('build/north-gate-studio-bays'))

if __name__=='__main__':run()
