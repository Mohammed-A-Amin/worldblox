import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from worldblox.grid import Grid
from worldblox.raster_pair import RasterPairSurvey


def test_native_raster_posts_and_source_checks(tmp_path):
    grid = Grid((0.,0.,.00006,.00006))
    folders = []
    for key, height in [('dtm',3.), ('surface',9.)]:
        folder = tmp_path/key
        folder.mkdir()
        a = np.full((12,12),height)
        if key == 'surface':
            a[3,3] = np.nan
        np.save(folder/'ground.npy',a)
        info = dict(bounds=grid.bounds,vertical_datum="metres",spacing_m=1.,margin_m=2.,
                    sha256=hashlib.sha256((folder/'ground.npy').read_bytes()).hexdigest())
        (folder/'source.json').write_text(json.dumps(info))
        folders.append(folder)
    adapter = RasterPairSurvey(grid,SimpleNamespace(provenance={}),*folders)
    xy,h = adapter.surface_observations((0,0,2,2))
    assert len(xy) == 9 and np.isnan(h).sum() == 1 and np.nanmean(h) == 9
    assert adapter.ground(.5,.5) == 3 and np.isnan(adapter.reference_surface(1.,1.))
    info['vertical_datum'] = 'different datum'
    (folders[1]/'source.json').write_text(json.dumps(info))
    with pytest.raises(ValueError,match="datum"):
        RasterPairSurvey(grid,SimpleNamespace(provenance={}),*folders)
