"""ShapeMatch scene-edge consistency and rotated search ROIs."""

import cv2
import numpy as np
import pytest

from falcocv.accuracy.synthetic import make_template, render_scene
from falcocv.core.vision_image import VisionImage
from falcocv.tools.shape_match.logic import ShapeMatch


def _tool(**params):
    tool = ShapeMatch()
    tool.params.update(
        {
            "search_roi": [0, 0, 0, 0, 0],
            "angle_start": -3.0,
            "angle_end": 3.0,
            "scale_start": 1.0,
            "scale_end": 1.0,
            "min_score": 0.2,
            "max_matches": 1,
            "max_features": 800,
            "edge_proposals": True,
            "show_search_roi": False,
            "show_found_region": False,
            "show_found_origin": False,
            "show_labels": False,
            "copy_overlays_to_input": False,
        }
    )
    tool.params.update(params)
    return tool


def _low_contrast_template():
    template = np.full((150, 200), 120, dtype=np.uint8)
    cv2.rectangle(template, (20, 20), (90, 80), 132, -1)
    cv2.circle(template, (140, 50), 25, 106, -1)
    cv2.line(template, (20, 120), (180, 100), 108, 6)
    return cv2.GaussianBlur(template, (0, 0), 2)


def test_low_contrast_training_fallback_matches_the_training_pose():
    template = _low_contrast_template()
    assert np.count_nonzero(cv2.Canny(template, 50, 150)) == 0

    scene = np.full((600, 800), 120, dtype=np.uint8)
    scene[350:500, 300:500] = template

    tool = _tool()
    tool._static_train_image = template.copy()
    tool.params["train_roi"] = [0, 0, 200, 150, 0]
    tool.train_pattern()

    assert tool._model_canny_fallback is True
    assert tool._search_factor > 1

    tool.inputs["input image"] = VisionImage(scene)
    tool.run()

    assert tool.last_error is None
    results = tool.outputs["results"]
    assert len(results) == 1
    result = results[0]
    assert result.x == pytest.approx(400.0, abs=2.0)
    assert result.y == pytest.approx(425.0, abs=2.0)
    assert result.angle == pytest.approx(0.0, abs=0.5)
    assert result.scale == pytest.approx(1.0, abs=0.02)
    assert result.score > 0.9


def test_rotated_search_roi_respects_the_public_angle_range():
    template = make_template()
    height, width = template.shape[:2]
    angle = 10.0
    scene = render_scene(
        template,
        cx=200,
        cy=150,
        angle=angle,
        scene_size=(300, 400),
        seed=3,
    )
    image = VisionImage(scene, x=0.0, y=0.0, angle=angle)
    train_roi = image.image_to_fixture(
        [200 - width / 2, 150 - height / 2, width, height, angle]
    )
    search_roi = [
        train_roi[0] - 40,
        train_roi[1] - 40,
        train_roi[2] + 80,
        train_roi[3] + 80,
        0.0,
    ]

    tool = _tool(
        search_roi=search_roi,
        angle_start=angle - 3.0,
        angle_end=angle + 3.0,
    )
    tool._static_train_image = scene.copy()
    tool._static_train_fixture = {"x": 0.0, "y": 0.0, "angle": angle}
    tool.params["train_roi"] = train_roi
    tool.train_pattern()

    tool.inputs["input image"] = image
    tool.run()

    assert tool.last_error is None
    results = tool.outputs["results"]
    assert len(results) == 1
    result = results[0]
    assert result.x == pytest.approx(200.0, abs=2.0)
    assert result.y == pytest.approx(150.0, abs=2.0)
    assert result.angle == pytest.approx(angle, abs=0.5)
    assert result.scale == pytest.approx(1.0, abs=0.02)
    assert result.score > 0.9
