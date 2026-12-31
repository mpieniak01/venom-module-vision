import numpy as np
import pytest
from pydantic import ValidationError

from venom_module_vision import mission_overlap as m


def example():
    reference = dict(reference_sha256="b" * 64, anchors=[[1, 2]] * 6)
    return dict(
        rider=reference,
        xiaomi=reference,
        landmarks=[
            dict(group=str(i // 2), rider=[x, y], xiaomi=[300 - y * 2, x + 50])
            for i, (x, y) in enumerate(
                [
                    (10, 10),
                    (15, 12),
                    (90, 13),
                    (88, 16),
                    (40, 53),
                    (44, 57),
                    (17, 86),
                    (20, 81),
                    (86, 97),
                    (83, 92),
                ]
            )
        ],
    )


def check(record):
    return m.assess_overlap(m.PairReview.model_validate(record), (100, 100), (320, 240))


def test_agreement_is_only_a_pixel_diagnostic():
    result = check(example())
    assert result["within_pixel_tolerance"]
    assert result["groups"] == 5
    assert result["landmarks"] == 10
    for name in ("to_rider", "to_xiaomi"):
        assert result[name]["held_out_max_px"] < 1e-4
        assert result[name]["fit_max_px"] < 1e-4
        assert result[name]["hull_area_px2"] > 0
    assert "homography" not in result


def test_corners_of_one_feature_cannot_validate_each_other():
    spec = example()
    for p in spec["landmarks"][:2]:
        p["xiaomi"][0] += 3
    result = check(spec)
    assert not result["within_pixel_tolerance"]
    assert result["to_xiaomi"]["fit_max_px"] < 2
    assert result["to_xiaomi"]["held_out_by_group_px"]["0"] == pytest.approx(
        3, abs=1e-4
    )
    assert result["to_rider"]["held_out_by_group_px"]["0"] == pytest.approx(
        1.5, abs=1e-4
    )


@pytest.mark.parametrize(
    "view,point,error",
    [
        ("rider", [100, 0], "outside_image"),
        ("xiaomi", [1, 240], "outside_image"),
        ("rider", [15, 12], "duplicate_landmark"),
        ("xiaomi", [276, 65], "duplicate_landmark"),
        ("rider", [np.inf, 5], "finite"),
        ("xiaomi", [-1, 4], "greater_than_equal"),
    ],
)
def test_bad_points(view, point, error):
    spec = example()
    spec["landmarks"][0][view] = point
    with pytest.raises((ValueError, ValidationError), match=error):
        check(spec)


def test_too_few_features():
    spec = example()
    spec["landmarks"] = spec["landmarks"][:8]
    with pytest.raises(ValueError, match="independent"):
        check(spec)


def test_degenerate_when_single_off_axis_feature_is_omitted():
    spec = example()
    for i, p in enumerate(spec["landmarks"]):
        p["rider"] = [i * 6, 10 if i > 1 else 15 + i]
        p["xiaomi"] = [i * 12, 20 if i > 1 else 30 + 2 * i]
    with pytest.raises(ValueError, match="degenerate"):
        check(spec)


@pytest.mark.parametrize(
    "h,reason",
    [
        (None, "degenerate"),
        (np.zeros((3, 3)), "degenerate"),
        (np.array([[1, 0, 0], [0, 1, 0], [-0.02, 0, 1]]), "horizon"),
    ],
)
def test_invalid_projection(monkeypatch, h, reason):
    monkeypatch.setattr(m.cv2, "findHomography", lambda *a, **kw: (h, None))
    with pytest.raises(ValueError, match=reason):
        check(example())
