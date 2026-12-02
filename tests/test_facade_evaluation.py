import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import trimesh

from worldblox.facade_evaluation import (
    FacadeArtifact,
    assess_facades,
    empty_facade_packet,
    retarget_facade_packet,
)


def digest(x):
    return sha256(x).hexdigest()


@pytest.fixture()
def experiment(tmp_path):
    scene = trimesh.Scene()
    for x, name in ((-1, "pane"), (1, "stone")):
        mesh = trimesh.creation.box(extents=[1, 1, 0.2])
        mesh.apply_translation([x, 0, 4])
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    path = tmp_path / "asset.glb"
    path.write_bytes(scene.export(file_type="glb"))
    artifact = FacadeArtifact(path)
    packet = empty_facade_packet("map-1", ["street", "courtyard"], artifact.sha256)
    packet = retarget_facade_packet(
        packet,
        model_sha256=artifact.sha256,
        node_names=["pane", "stone"],
        origin_east_up_south_m=[0, 0, 0],
    )
    photo = {
        "session": "photographer/2020-07-01",
        "sha256": digest(b"photo"),
        "author": "Surveyor",
        "license": "CC0",
        "source_url": "https://example.org/view.jpg",
    }
    annotations = {
        "image_size_px": [100, 100],
        "original_sha256": photo["sha256"],
        "window": [[25, 50]],
        "wall": [[75, 50]],
    }
    buf = json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode()
    packet["aperture_node_globs"] = ["pane"]
    packet["views"] = [
        {
            "id": "east-1",
            "face": "street",
            "role": "heldout",
            "reservation": "exposed",
            "blind_model_sha256": artifact.sha256,
            "photo": photo,
            "annotation": {"data": annotations, "sha256": digest(buf)},
            "camera": {
                "intrinsics_px": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                "cv_camera_to_region_m": np.eye(4).tolist(),
                "control_count": 6,
                "control_p90_px": 0.3,
            },
            "probe_groups": [
                {"id": "apertures", "field": "window", "expects": "opening"},
                {"id": "opaque", "field": "wall", "expects": "solid"},
            ],
            "thresholds": {
                "basis": "Synthetic fixture set before construction",
                "min_controls": 4,
                "max_control_p90_fraction": 0.01,
                "groups": {
                    g: {"min_probes": 1, "min_match_fraction": 1.0}
                    for g in ("apertures", "opaque")
                },
            },
        }
    ]
    return artifact, packet


def test_visible_probes_and_unseen_walls_are_separate(experiment):
    artifact, packet = experiment
    report = assess_facades(artifact, packet)
    view = report["views"][0]
    assert view["exposure"] == "independent_replay"
    assert view["groups"] == {
        "apertures": {"matches": 1, "probes": 1},
        "opaque": {"matches": 1, "probes": 1},
    }
    assert [h["node"] for h in view["samples"]] == ["pane", "stone"]
    assert view["gate"]["status"] == "pass"
    assert report["faces"]["courtyard"]["status"] == "unobserved"
    assert not report["all_faces_pass_blind_sample_gates"]
    # Rotating/newly displacing the delivered object changes actual rays even with the same source annotation.
    shifted = retarget_facade_packet(
        packet,
        model_sha256=artifact.sha256,
        node_names=["pane", "stone"],
        origin_east_up_south_m=[20, 0, 0],
    )
    assert (
        assess_facades(artifact, shifted)["views"][0]["gate"]["status"]
        == "below_threshold"
    )


@pytest.mark.parametrize("collision", ["session", "sha256"])
def test_training_capture_or_republished_image_can_never_be_blind(
    experiment, collision
):
    artifact, packet = experiment
    photo = packet["views"][0]["photo"]
    record = {"sha256": digest(b"different file"), "session": "different"}
    record[collision] = photo[collision]
    packet["construction_photos"] = [record]
    assert assess_facades(artifact, packet)["faces"]["street"]["status"] == "fit_only"


def test_fresh_reservation_claims_session_once_across_artifacts(experiment, tmp_path):
    artifact, packet = experiment
    view = packet["views"][0]
    view.update(reservation="reserved", preregistration="frozen-pilot-plan")
    with pytest.raises(ValueError, match="ledger"):
        assess_facades(artifact, packet)
    ledger = tmp_path / "exposures.sqlite"
    assert assess_facades(artifact, packet, exposure_ledger=ledger)["faces"]["street"][
        "blind_sample_gate_passed"
    ]
    assert (
        assess_facades(artifact, packet, exposure_ledger=ledger)["faces"]["street"][
            "status"
        ]
        == "independent_replay"
    )
    view["blind_model_sha256"] = digest(b"another model")
    with pytest.raises(ValueError, match="different model"):
        assess_facades(artifact, packet, exposure_ledger=ledger)


def test_stale_target_source_and_unknown_nodes_fail_closed(experiment):
    artifact, packet = experiment
    bad = deepcopy(packet)
    bad["target"]["sha256"] = digest(b"wrong")
    with pytest.raises(ValueError, match="target hash"):
        assess_facades(artifact, bad)
    bad = deepcopy(packet)
    bad["views"][0]["annotation"]["data"]["wall"] = [[22, 60]]
    with pytest.raises(ValueError, match="Annotation hash"):
        assess_facades(artifact, bad)
    packet["target"]["nodes"] = ["nonexistent"]
    with pytest.raises(ValueError, match="missing"):
        assess_facades(artifact, packet)


def test_unobserved_packet_requires_no_mesh_or_photo_inference(experiment):
    artifact, _ = experiment
    result = assess_facades(
        artifact, empty_facade_packet("outside-berkeley", ["street"], artifact.sha256)
    )
    assert result["faces_with_independent_measurements"] == 0
    assert result["selected_nodes"] == 0 and result["views"] == []


def test_occluding_wall_blocks_a_recessed_modeled_window(experiment, tmp_path):
    artifact, packet = experiment
    scene = artifact.scene.copy()
    block = trimesh.creation.box(extents=(1.3, 1.3, 0.2))
    block.apply_translation((-0.75, 0, 3.0))
    scene.add_geometry(block, node_name="wall_in_front")
    candidate = tmp_path / "changed.glb"
    candidate.write_bytes(scene.export(file_type="glb"))
    changed = FacadeArtifact(candidate)
    binding = retarget_facade_packet(
        packet,
        model_sha256=changed.sha256,
        node_names=scene.graph.nodes_geometry,
        origin_east_up_south_m=(0, 0, 0),
    )
    view = assess_facades(changed, binding)["views"][0]
    assert view["samples"][0]["node"] == "wall_in_front"
    assert view["groups"]["apertures"]["matches"] == 0
    assert view["exposure"] == "independent_replay"
