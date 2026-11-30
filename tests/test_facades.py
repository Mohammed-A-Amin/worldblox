from io import BytesIO

import numpy as np
import trimesh

from worldblox.facades import apply_facade
from worldblox.grid import Grid


class FlatGround:
    def ground(self, x, z):
        return np.asarray(x) * 0 + 93.0


def test_registered_landmark_exports_photo_openings_as_solid_mesh():
    original = [("building", trimesh.creation.box())]
    chunks, meta = apply_facade("w24024509", Grid(), FlatGround(), original, {})
    scene = trimesh.Scene(dict(chunks))
    loaded = trimesh.load(BytesIO(scene.export(file_type="glb")), file_type="glb")
    assert meta["facade_openings"] == 12
    openings = [m for k,m in loaded.geometry.items() if k.startswith("observed_openings")]
    assert sum(len(m.split()) for m in openings) == 2 * meta["facade_openings"]
    for mesh in openings:
        assert mesh.is_volume and np.isfinite(mesh.vertices).all()
        assert mesh.bounds[0, 1] > 93
    panel = loaded.geometry["observed_masonry"]
    assert panel.is_volume
    assert panel.visual.material.baseColorTexture.size == (1024, 512)
    assert 120 < meta["facade_textured_m2"] < 250
    assert meta["facade_evidence"]["independent_photo_groups"] == 1


def test_missing_photo_observations_leave_inputs_intact():
    chunks = [("building", trimesh.creation.box())]
    meta = {"facade": "exterior shell"}
    result, details = apply_facade("w123", Grid(), FlatGround(), chunks, meta)
    assert result is chunks
    assert details is meta
