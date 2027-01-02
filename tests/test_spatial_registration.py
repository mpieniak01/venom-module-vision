"""Planar registration controls must remain independent of fitting."""

import json

import numpy as np
import pytest

from venom_module_vision.map_catalog import MapCatalog
from venom_module_vision.spatial_map import MapDocument
from venom_module_vision.spatial_registration import (
    RegistrationRequest,
    SpatialRegistrationRequest,
    main,
    register_catalogued,
    register_planar,
    register_spatial,
)

FIT = ((0, 0), (4, 0), (0, 3), (4, 3))
CHECK = ((1, 1), (2, 1), (1, 2))


def spatial_request(transform=lambda p: (-p[1] + 8, p[0] + 2, p[2] + 0.5)):
    fit = ((0, 0, 0), (3, 0, 0), (0, 2, 0), (0, 0, 2))
    check = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2))
    base = request().model_dump()

    def controls(points, prefix):
        return tuple(
            {
                "point_id": f"{prefix}-{i}",
                "source_xyz": point,
                "target_xyz": transform(point),
                "measurement_sha256": "a" * 64,
            }
            for i, point in enumerate(points)
        )

    base.update(fit=controls(fit, "fit"), check=controls(check, "check"))
    return SpatialRegistrationRequest.model_validate(base)


def test_spatial_fit_independent_metric_control_volume():
    original = spatial_request()
    result = register_spatial(original)
    assert result.status == "validated"
    np.testing.assert_allclose(
        result.rotation, ((0, -1, 0), (1, 0, 0), (0, 0, 1)), atol=1e-9
    )
    np.testing.assert_allclose(result.translation_m, (8, 2, 0.5), atol=1e-9)
    assert result.check.max_m < 1e-9
    bad = original.check[0].model_copy(update={"target_xyz": (9, 3, 1.5)})
    changed = register_spatial(
        original.model_copy(update={"check": (bad, *original.check[1:])})
    )
    assert changed.status == "invalid"
    assert changed.fit == result.fit
    assert changed.reason == "residual_threshold_exceeded"
    unverified = original.source.model_copy(update={"metric_verified": False})
    assert (
        register_spatial(original.model_copy(update={"source": unverified})).status
        == "pending"
    )


def test_spatial_reflection_and_degenerate_floor_only_controls():
    reflected = register_spatial(spatial_request(lambda p: (-p[0], p[1], p[2])))
    assert reflected.reason == "reflection_detected"
    original = spatial_request()
    plane = tuple(
        item.model_copy(update={"source_xyz": (*item.source_xyz[:2], 0)})
        for item in original.fit
    )
    assert (
        register_spatial(original.model_copy(update={"fit": plane})).reason
        == "degenerate_controls"
    )


def request(transform=lambda p: (-p[1] + 8, p[0] + 2), **changes):
    def map_basis(name, **kwargs):
        return {
            "map_id": name,
            "revision": "1",
            "frame_id": name,
            "sha256": "a" * 64,
            "unit": "m",
            "metric_verified": True,
        } | kwargs

    def controls(points, prefix):
        return tuple(
            {
                "point_id": f"{prefix}-{index}",
                "source_xy": point,
                "target_xy": transform(point),
            }
            for index, point in enumerate(points)
        )

    data = {
        "version": 1,
        "source": map_basis("a"),
        "target": map_basis("b"),
        "fit": controls(FIT, "fit"),
        "check": controls(CHECK, "check"),
        "max_fit_error_m": 0.05,
        "max_check_error_m": 0.05,
    }
    data.update(changes)
    return RegistrationRequest.model_validate(data)


def test_known_rigid_transform_and_independent_check():
    result = register_planar(request())
    assert result.status == "validated"
    assert result.method == "se2"
    assert result.scale == 1
    np.testing.assert_allclose(result.rotation, ((0, -1), (1, 0)), atol=1e-9)
    np.testing.assert_allclose(result.translation_m, (8, 2), atol=1e-9)
    assert result.fit.max_m < 1e-9
    assert result.check.max_m < 1e-9


def test_bad_heldout_does_not_change_fit():
    control = request().check[0].model_copy(update={"target_xy": (8, 3)})
    original = request()
    changed = original.model_copy(update={"check": (control, *original.check[1:])})
    result = register_planar(changed)
    assert result.status == "invalid"
    assert result.reason == "residual_threshold_exceeded"
    assert result.rotation == register_planar(original).rotation
    assert result.fit == register_planar(original).fit
    assert result.check.max_m == pytest.approx(1.0)


def test_similarity_is_diagnostic_and_metric_scale_is_not_silently_adjusted():
    original = request(lambda p: (0.25 * p[0] + 1, 0.25 * p[1] - 2))
    assert register_planar(original).status == "invalid"
    cells = original.source.model_copy(
        update={"unit": "cell", "metric_verified": False}
    )
    result = register_planar(original.model_copy(update={"source": cells}))
    assert result.status == "pending"
    assert result.method == "sim2_diagnostic"
    assert result.scale == pytest.approx(0.25)
    assert result.check.max_m < 1e-9


def test_reflection_and_degenerate_control_layouts():
    reflected = register_planar(request(lambda p: (-p[0], p[1])))
    assert reflected.reason == "reflection_detected"
    assert reflected.rotation is None
    original = request()
    controls = tuple(
        control.model_copy(update={"source_xy": (float(index), 0.0)})
        for index, control in enumerate(original.fit)
    )
    collinear = register_planar(original.model_copy(update={"fit": controls}))
    assert collinear.reason == "degenerate_controls"


@pytest.mark.parametrize("condition", ["point_id", "source_xy", "target_xy"])
def test_same_point_cannot_be_fit_and_check(condition):
    original = request().model_dump()
    repeated = dict(original["check"][0])
    repeated[condition] = original["fit"][0][condition]
    original["check"] = (repeated, *original["check"][1:])
    with pytest.raises(ValueError, match="nonindependent"):
        RegistrationRequest.model_validate(original)


def test_reject_unqualified_target_and_unsupported_units():
    original = request().model_dump()
    original["target"]["metric_verified"] = False
    with pytest.raises(ValueError, match="qualified_metric_target"):
        RegistrationRequest.model_validate(original)
    original["target"]["unit"] = "cell"
    original["target"]["metric_verified"] = True
    with pytest.raises(ValueError, match="metric_verification_requires_metres"):
        RegistrationRequest.model_validate(original)


def test_same_revision_rejected_even_when_qualification_flags_differ():
    original = request().model_dump()
    original["source"] = original["target"] | {"metric_verified": False}
    with pytest.raises(ValueError, match="source_and_target_must_be_distinct"):
        RegistrationRequest.model_validate(original)


def catalog_request(tmp_path, pending=False, other_level=False):
    catalog = MapCatalog(tmp_path)
    data = request().model_dump()
    for key in ("source", "target"):
        name = data[key]["map_id"]
        status = "pending" if pending and key == "source" else "validated"
        document = MapDocument.model_validate(
            {
                "schema_version": 1,
                "map_id": name,
                "revision": "1",
                "created_ms": 1000,
                "level": "upper" if other_level and key == "target" else "ground",
                "status": status,
                "frame": {
                    "id": name,
                    "unit": "m",
                    "handedness": "right",
                    "axes": ["x", "y", "z"],
                },
                "sources": [{"source_id": name, "revision": "s1"}],
                "layers": [
                    {
                        "kind": "points",
                        "layer_id": "p",
                        "source_id": name,
                        "source_revision": "s1",
                        "frame_id": name,
                        "vertices": [[0, 0, 0]],
                        "status": status,
                    }
                ],
            }
        )
        data[key]["sha256"] = catalog.import_map(document).sha256
    return catalog, RegistrationRequest.model_validate(data)


def test_catalog_bound_request(tmp_path):
    catalog, original = catalog_request(tmp_path)
    assert register_catalogued(original, catalog).status == "validated"
    wrong = original.source.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="reference_mismatch"):
        register_catalogued(original.model_copy(update={"source": wrong}), catalog)


def test_catalog_rejects_conflicting_explicit_floor(tmp_path):
    catalog, original = catalog_request(tmp_path, other_level=True)
    with pytest.raises(ValueError, match="registration_map_scope_mismatch"):
        register_catalogued(original, catalog)


def test_catalog_rejects_unqualified_basis(tmp_path):
    catalog, original = catalog_request(tmp_path, pending=True)
    with pytest.raises(ValueError, match="basis_unverified"):
        register_catalogued(original, catalog)
    pending = original.source.model_copy(update={"metric_verified": False})
    assert (
        register_catalogued(
            original.model_copy(update={"source": pending}), catalog
        ).status
        == "pending"
    )


def test_cli(tmp_path, capsys):
    catalog, original = catalog_request(tmp_path)
    file = tmp_path / "request.json"
    file.write_text(original.model_dump_json())
    args = [str(file), "--catalog", str(catalog.root)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "validated"
    file.write_text("invalid")
    assert main(args) == 2
    assert capsys.readouterr().err


def test_spatial_translation_can_exceed_individual_control_coordinate_limit():
    original = spatial_request(lambda p: p)
    payload = json.loads(original.model_dump_json())
    for key in ("fit", "check"):
        for control in payload[key]:
            control["source_xyz"][0] -= 750_000_000
            control["target_xyz"][0] += 750_000_000
    result = register_spatial(
        SpatialRegistrationRequest.model_validate_json(json.dumps(payload))
    )
    assert result.status == "validated"
    np.testing.assert_allclose(result.translation_m, [1_500_000_000, 0, 0], atol=1e-5)
