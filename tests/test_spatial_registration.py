"""Planar registration controls must remain independent of fitting."""

import json

import numpy as np
import pytest

from venom_module_vision.spatial_registration import (
    RegistrationRequest,
    main,
    register_planar,
)

FIT = ((0, 0), (4, 0), (0, 3), (4, 3))
CHECK = ((1, 1), (2, 1), (1, 2))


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
    changed = original.model_copy(update={"check": (control,) + original.check[1:]})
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


def test_cli(tmp_path, capsys):
    file = tmp_path / "request.json"
    file.write_text(request().model_dump_json())
    assert main([str(file)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "validated"
    file.write_text("invalid")
    assert main([str(file)]) == 2
    assert capsys.readouterr().err
