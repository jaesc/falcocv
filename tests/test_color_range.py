"""Color Range tool: HSV segmentation, ROI, morphology, overlays and 3D."""

import base64
import json

import cv2
import numpy as np
import pytest

from falcocv.core.overlay_layer import OverlayType
from falcocv.core.vision_image import VisionImage
from falcocv.tools.color_range.logic import (
    ColorRange,
    ColorRangeResult,
    hsv_range_around,
    sample_hsv,
)


def _make_tool(**params):
    tool = ColorRange()
    tool.params.update(params)
    return tool


def _run(tool, image):
    tool.inputs["input image"] = image
    tool.run()
    return tool.outputs


def test_hsv_range_around_handles_wrap_and_tolerance():
    assert hsv_range_around(0, 255, 255) == (170, 10, 195, 255, 195, 255)
    assert hsv_range_around(2, 200, 180) == (172, 12, 140, 255, 120, 240)
    assert hsv_range_around(178, 128, 128) == (168, 8, 68, 188, 68, 188)
    assert hsv_range_around(90, 10, 250, hue_tolerance=90) == (
        0,
        179,
        0,
        70,
        190,
        255,
    )
    assert hsv_range_around(60, 10, 250, hue_tolerance=5, sv_tolerance=20) == (
        55,
        65,
        0,
        30,
        230,
        255,
    )


def test_sample_hsv_for_color_and_grayscale():
    assert sample_hsv(np.array([[[0, 0, 255]]], np.uint8), 0, 0) == (0, 255, 255)
    assert sample_hsv(np.array([[[0, 255, 0]]], np.uint8), 0, 0) == (60, 255, 255)
    gray = np.array([[120]], np.uint8)
    assert sample_hsv(gray, 0, 0) == (0, 0, 120)
    one_channel = np.array([[[120]]], np.uint8)
    assert sample_hsv(one_channel, 0, 0) == (0, 0, 120)


def test_selects_matching_color_and_reports_exact_statistics():
    image = np.full((120, 180, 3), (40, 40, 40), np.uint8)
    image[20:60, 20:70] = (0, 255, 0)
    image[70:110, 90:150] = (0, 0, 255)

    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, VisionImage(image))
    assert tool.last_error is None

    result = outputs["results"][0]
    assert isinstance(result, ColorRangeResult)
    assert result.pixels == 2000
    assert result.coverage == pytest.approx(2000 / (120 * 180))
    assert result.centroid_x == pytest.approx(44.5)
    assert result.centroid_y == pytest.approx(39.5)
    assert result.bbox_x == pytest.approx(20.0)
    assert result.bbox_y == pytest.approx(20.0)
    assert result.bbox_width == pytest.approx(50.0)
    assert result.bbox_height == pytest.approx(40.0)

    mask = outputs["binary mask"].data
    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert cv2.countNonZero(mask) == 2000
    assert mask[30, 30] == 255
    assert mask[80, 100] == 0
    assert mask[5, 5] == 0


def test_hue_wrap_selects_reds_on_both_sides_of_zero():
    hues = np.array([175, 179, 0, 1, 5, 6, 90], dtype=np.uint8)
    hsv = np.zeros((10, 70, 3), np.uint8)
    for index, hue in enumerate(hues):
        hsv[:, index * 10:(index + 1) * 10, 0] = hue
        hsv[:, index * 10:(index + 1) * 10, 1] = 255
        hsv[:, index * 10:(index + 1) * 10, 2] = 255
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    tool = _make_tool(
        h_min=175,
        h_max=5,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, VisionImage(image))
    mask = outputs["binary mask"].data

    for index in range(5):
        assert mask[5, index * 10 + 5] == 255
    assert mask[5, 5 * 10 + 5] == 0
    assert mask[5, 6 * 10 + 5] == 0
    assert outputs["results"][0].pixels == 5 * 10 * 10


def test_grayscale_input_is_treated_as_neutral_color():
    image = np.full((40, 60), 30, np.uint8)
    image[10:30, 15:45] = 120

    tool = _make_tool(
        h_min=0,
        h_max=0,
        s_min=0,
        s_max=0,
        v_min=100,
        v_max=140,
    )
    outputs = _run(tool, VisionImage(image))
    mask = outputs["binary mask"].data
    result = outputs["results"][0]

    assert result.pixels == 600
    assert result.coverage == pytest.approx(600 / (40 * 60))
    assert result.centroid_x == pytest.approx(29.5)
    assert result.centroid_y == pytest.approx(19.5)
    assert np.array_equal(
        mask,
        np.where((np.indices((40, 60))[0] >= 10)
                 & (np.indices((40, 60))[0] < 30)
                 & (np.indices((40, 60))[1] >= 15)
                 & (np.indices((40, 60))[1] < 45), 255, 0).astype(np.uint8),
    )


def test_inverted_saturation_range_yields_empty_mask():
    image = np.full((20, 30, 3), (0, 0, 255), np.uint8)
    tool = _make_tool(s_min=200, s_max=100)
    outputs = _run(tool, VisionImage(image))

    assert outputs["binary mask"].data.shape == (20, 30)
    assert cv2.countNonZero(outputs["binary mask"].data) == 0
    result = outputs["results"][0]
    assert result.pixels == 0
    assert result.coverage == 0.0
    assert (result.centroid_x, result.centroid_y) == (0.0, 0.0)
    assert (result.bbox_x, result.bbox_y, result.bbox_width, result.bbox_height) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_fixture_roi_restricts_mask_and_reports_image_coordinates():
    image = np.full((120, 140, 3), (50, 50, 50), np.uint8)
    image[25:45, 20:50] = (0, 0, 255)
    image[80:100, 80:100] = (0, 0, 255)

    vision = VisionImage(image, x=5.0, y=7.0, angle=0.0)
    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=150,
        s_max=255,
        v_min=150,
        v_max=255,
        roi=[10.0, 10.0, 40.0, 40.0, 0.0],
    )
    outputs = _run(tool, vision)
    mask = outputs["binary mask"].data
    result = outputs["results"][0]

    assert result.pixels == 600
    assert result.coverage == pytest.approx(600 / 1600)
    assert result.centroid_x == pytest.approx(34.5)
    assert result.centroid_y == pytest.approx(34.5)
    assert result.bbox_x == pytest.approx(20.0)
    assert result.bbox_y == pytest.approx(25.0)
    assert result.bbox_width == pytest.approx(30.0)
    assert result.bbox_height == pytest.approx(20.0)
    assert mask[34, 34] == 255
    assert mask[90, 90] == 0
    assert cv2.countNonZero(mask) == 600


def test_rotated_fixture_roi_mask_and_stats_align_with_full_mask():
    image = np.full((240, 320, 3), (40, 40, 40), np.uint8)
    cv2.circle(image, (160, 120), 26, (0, 0, 255), -1)

    vision = VisionImage(image, x=160.0, y=120.0, angle=27.0)
    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=150,
        s_max=255,
        v_min=150,
        v_max=255,
        roi=[-45.0, -35.0, 90.0, 70.0, 0.0],
    )
    outputs = _run(tool, vision)
    mask = outputs["binary mask"].data
    result = outputs["results"][0]

    assert mask.shape == image.shape[:2]
    rows, cols = np.nonzero(mask)
    assert len(cols) > 1500
    assert result.pixels == len(cols)
    assert result.coverage == pytest.approx(len(cols) / (90 * 70))
    assert result.centroid_x == pytest.approx(cols.mean(), abs=1.0)
    assert result.centroid_y == pytest.approx(rows.mean(), abs=1.0)
    assert result.bbox_x == pytest.approx(cols.min(), abs=2.0)
    assert result.bbox_y == pytest.approx(rows.min(), abs=2.0)
    assert result.bbox_width == pytest.approx(cols.max() - cols.min() + 1, abs=3.0)
    assert result.bbox_height == pytest.approx(rows.max() - rows.min() + 1, abs=3.0)
    assert mask[0, 0] == 0


def test_morphology_removes_noise_fills_hole_and_invert_complements():
    image = np.zeros((100, 100, 3), np.uint8)
    image[30:70, 30:70] = 255
    image[10, 10] = 255
    image[50, 50] = 0

    clean = _make_tool(
        v_min=128,
        open_kernel=5,
        close_kernel=5,
        morph_shape="Rectangle",
    )
    clean_outputs = _run(clean, VisionImage(image))
    clean_mask = clean_outputs["binary mask"].data
    assert clean_outputs["results"][0].pixels == 1600
    assert clean_mask[10, 10] == 0
    assert clean_mask[50, 50] == 255
    assert clean_mask[35, 35] == 255

    inverted = _make_tool(
        v_min=128,
        open_kernel=5,
        close_kernel=5,
        morph_shape="Rectangle",
        invert=True,
    )
    inverted_outputs = _run(inverted, VisionImage(image))
    assert np.array_equal(
        inverted_outputs["binary mask"].data,
        cv2.bitwise_not(clean_mask),
    )
    assert inverted_outputs["results"][0].pixels == 10000 - 1600


def test_blur_changes_the_mask():
    image = np.zeros((60, 60, 3), np.uint8)
    image[:, :30] = (0, 0, 255)
    image[:, 30:] = (255, 0, 0)
    params = dict(
        h_min=170,
        h_max=10,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )

    sharp = _run(_make_tool(**params), VisionImage(image))
    blurred = _run(_make_tool(blur_kernel=5, **params), VisionImage(image))

    assert sharp["results"][0].pixels == 60 * 30
    assert blurred["results"][0].pixels != sharp["results"][0].pixels
    assert not np.array_equal(
        sharp["binary mask"].data, blurred["binary mask"].data
    )


def test_roi_only_output_crops_annotated_image_but_mask_stays_full_size():
    image = np.zeros((80, 120, 3), np.uint8)
    image[20:50, 30:70] = (0, 255, 0)
    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
        roi=[10.0, 10.0, 80.0, 60.0, 0.0],
        output_mode="ROI Only",
    )
    outputs = _run(tool, VisionImage(image))
    out = outputs["output image"]

    assert out.data.shape == (60, 80, 3)
    assert np.array_equal(out.data, image[10:70, 10:90])
    assert outputs["binary mask"].data.shape == (80, 120)
    assert outputs["results"][0].pixels == 40 * 30

    refs = {
        element.ref_id
        for layer in out.overlay_layers.values()
        for element in layer.elements
        if element.source_tool == tool.name
    }
    assert "color_bbox" in refs
    assert "color_centroid" in refs
    bbox = next(
        element
        for layer in out.overlay_layers.values()
        for element in layer.elements
        if element.source_tool == tool.name
        and element.ref_id == "color_bbox"
    )
    assert bbox.data["roi"][:2] == pytest.approx([20.0, 10.0])


def test_overlays_are_owned_stable_inherited_and_pixels_unchanged():
    image = np.zeros((60, 80, 3), np.uint8)
    image[15:45, 20:60] = (0, 255, 0)
    vision = VisionImage(image)
    upstream = vision.get_overlay_layer("default", source_tool="Upstream")
    upstream.add_point((5.0, 5.0), ref_id="upstream_point")

    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, vision)
    out = outputs["output image"]

    assert out.data is image
    assert outputs["output image"].data is image
    out_elements = [
        element
        for layer in out.overlay_layers.values()
        for element in layer.elements
    ]
    assert any(
        element.source_tool == "Upstream" and element.ref_id == "upstream_point"
        for element in out_elements
    )
    own_refs = {
        element.ref_id
        for element in out_elements
        if element.source_tool == tool.name
        and element.ref_id
    }
    assert {"color_bbox", "color_centroid"} <= own_refs
    assert any(
        element.source_tool == tool.name and element.element_type.name == "TEXT"
        for element in out_elements
    )

    def _own_on_input():
        return [
            element
            for layer in vision.overlay_layers.values()
            for element in layer.elements
            if element.source_tool == tool.name
        ]

    first_count = len(_own_on_input())
    assert first_count > 0
    _run(tool, vision)
    assert len(_own_on_input()) == first_count


def _own_elements(output, tool):
    return [
        element
        for layer in output.overlay_layers.values()
        for element in layer.elements
        if element.source_tool == tool.name
    ]


def _own_mask_elements(output, tool):
    return [
        element
        for element in _own_elements(output, tool)
        if element.element_type == OverlayType.MASK
    ]


def test_mask_overlay_reuses_binary_mask_and_sits_under_results():
    image = np.zeros((50, 70, 3), np.uint8)
    image[10:30, 15:45] = (0, 255, 0)
    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, VisionImage(image))
    out = outputs["output image"]
    binary_mask = outputs["binary mask"].data
    elements = _own_elements(out, tool)
    masks = [e for e in elements if e.element_type == OverlayType.MASK]

    assert len(masks) == 1
    mask_element = masks[0]
    assert mask_element.ref_id == "color_mask"
    assert mask_element.data["mask"] is binary_mask
    assert tuple(mask_element.data["origin"]) == (0.0, 0.0)
    assert tuple(mask_element.data["color"]) == (255, 255, 0)
    assert mask_element.data["fill_alpha"] == pytest.approx(0.35)
    assert out.data is image

    bbox_index = next(
        i for i, element in enumerate(elements)
        if element.ref_id == "color_bbox"
    )
    assert elements.index(mask_element) < bbox_index


def test_mask_overlay_options_toggle_alpha_and_color():
    image = np.zeros((30, 30, 3), np.uint8)
    image[5:25, 5:25] = (0, 255, 0)
    range_params = dict(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )

    tool = _make_tool(
        mask_overlay_alpha=0.6,
        mask_overlay_color=[0, 255, 255],
        **range_params,
    )
    outputs = _run(tool, VisionImage(image))
    mask_element = _own_mask_elements(outputs["output image"], tool)[0]
    assert mask_element.data["fill_alpha"] == pytest.approx(0.6)
    assert tuple(mask_element.data["color"]) == (0, 255, 255)

    clamped = _make_tool(
        mask_overlay_alpha=2.0,
        mask_overlay_color=[300, -5, 40],
        **range_params,
    )
    outputs = _run(clamped, VisionImage(image))
    mask_element = _own_mask_elements(outputs["output image"], clamped)[0]
    assert mask_element.data["fill_alpha"] == pytest.approx(1.0)
    assert tuple(mask_element.data["color"]) == (255, 0, 40)

    hidden = _make_tool(show_mask_overlay=False, **range_params)
    outputs = _run(hidden, VisionImage(image))
    assert _own_mask_elements(outputs["output image"], hidden) == []

    transparent = _make_tool(mask_overlay_alpha=0.0, **range_params)
    outputs = _run(transparent, VisionImage(image))
    assert _own_mask_elements(outputs["output image"], transparent) == []


def test_mask_overlay_roi_only_uses_cropped_mask_and_order():
    image = np.zeros((80, 120, 3), np.uint8)
    image[20:50, 30:70] = (0, 255, 0)
    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
        roi=[10.0, 10.0, 80.0, 60.0, 0.0],
        output_mode="ROI Only",
    )
    outputs = _run(tool, VisionImage(image))
    out = outputs["output image"]
    elements = _own_elements(out, tool)
    mask_elements = [e for e in elements if e.element_type == OverlayType.MASK]

    assert len(mask_elements) == 1
    cropped_mask = mask_elements[0].data["mask"]
    assert cropped_mask.shape == out.data.shape[:2]
    assert np.array_equal(
        cropped_mask, outputs["binary mask"].data[10:70, 10:90]
    )
    assert elements[0].element_type == OverlayType.MASK
    assert elements[1].ref_id == "color_bbox"
    assert elements[2].element_type == OverlayType.POINT
    assert elements[3].element_type == OverlayType.TEXT


def test_mask_overlay_roi_only_rotated_roi_aligns_with_crop():
    image = np.zeros((160, 200, 3), np.uint8)
    cv2.circle(image, (100, 80), 18, (0, 0, 255), -1)
    vision = VisionImage(image, x=100.0, y=80.0, angle=25.0)
    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=150,
        s_max=255,
        v_min=150,
        v_max=255,
        roi=[-35.0, -30.0, 70.0, 60.0, 0.0],
        output_mode="ROI Only",
    )
    outputs = _run(tool, vision)
    out = outputs["output image"]
    mask_element = _own_mask_elements(out, tool)[0]
    cropped_mask = mask_element.data["mask"]

    assert out.data.shape == (60, 70, 3)
    assert cropped_mask.shape == out.data.shape[:2]
    assert cv2.countNonZero(cropped_mask) > 500
    assert cropped_mask[30, 35] == 255
    assert cropped_mask[0, 0] == 0


def test_mask_overlay_render_blends_color_alpha_and_origin():
    image = np.zeros((4, 5, 3), np.uint8)
    image[:, :] = (0, 0, 255)
    vision = VisionImage(image)
    layer = vision.get_overlay_layer("default", source_tool="Color Range")
    mask = np.zeros((2, 2), np.uint8)
    mask[:, :] = 255
    layer.add_mask(
        mask,
        origin=(2.0, 1.0),
        color=(255, 255, 0),
        fill_alpha=0.5,
        ref_id="mask",
    )
    rendered = vision.render_overlays()

    assert np.array_equal(rendered[1:3, 2:4], np.full((2, 2, 3), 127, np.uint8))
    assert np.array_equal(rendered[0, 0], np.array([0, 0, 255], np.uint8))
    assert np.array_equal(rendered[3, 4], np.array([0, 0, 255], np.uint8))

    opaque = VisionImage(image.copy())
    opaque_layer = opaque.get_overlay_layer("default", source_tool="Color Range")
    opaque_layer.add_mask(
        mask,
        origin=(0.0, 0.0),
        color=(255, 255, 0),
        fill_alpha=1.0,
    )
    opaque_render = opaque.render_overlays()
    assert np.array_equal(
        opaque_render[:2, :2], np.full((2, 2, 3), (255, 255, 0), np.uint8)
    )


def test_mask_overlay_web_payload_is_json_safe_and_tinted():
    from falcocv.web.image_utils import encode_vision_image

    image = np.zeros((30, 40, 3), np.uint8)
    image[5:25, 10:30] = (0, 255, 0)
    tool = _make_tool(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, VisionImage(image))
    payload = encode_vision_image(outputs["output image"])
    encoded = json.dumps(payload)

    assert encoded
    mask_overlay = next(
        overlay for overlay in payload["overlays"]
        if overlay["element_type"] == "mask"
    )
    data = mask_overlay["data"]
    assert "mask" not in data
    assert data["mask_width"] == 40
    assert data["mask_height"] == 30
    raw = base64.b64decode(data["mask_b64"])
    decoded = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    assert decoded.shape == (30, 40, 4)
    assert np.array_equal(decoded[:, :, 3], outputs["binary mask"].data)
    assert tuple(decoded[10, 15, :3]) == (255, 255, 0)


def test_copy_overlays_to_input_false_leaves_input_overlays_unchanged():
    image = np.zeros((40, 40, 3), np.uint8)
    image[10:30, 10:30] = (0, 0, 255)
    vision = VisionImage(image)
    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
        copy_overlays_to_input=False,
    )
    outputs = _run(tool, vision)
    assert outputs["results"][0].pixels == 400
    assert not any(
        element.source_tool == tool.name
        for layer in vision.overlay_layers.values()
        for element in layer.elements
    )


def test_3d_cloud_and_calibration_propagate_without_regeneration():
    image = np.zeros((30, 40, 3), np.uint8)
    image[5:20, 5:20] = (0, 0, 255)
    vision = VisionImage(
        image,
        x=1.5,
        y=2.5,
        angle=3.5,
        scale_x=0.1,
        scale_y=0.2,
        scale_z=0.3,
        offset_z=4.0,
    )
    cloud = {"points": np.zeros((2, 3), np.float32)}
    vision._3d_data = cloud
    vision._3d_cache_key = ("depth", 123)

    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, vision)
    out = outputs["output image"]

    assert out._3d_data is cloud
    assert out._3d_cache_key == ("depth", 123)
    assert (out.x, out.y, out.angle) == pytest.approx((1.5, 2.5, 3.5))
    assert (out.scale_x, out.scale_y, out.scale_z, out.offset_z) == pytest.approx(
        (0.1, 0.2, 0.3, 4.0)
    )


def test_bgra_input_is_supported():
    image = np.zeros((30, 30, 4), np.uint8)
    image[5:25, 5:25] = (0, 0, 255, 255)
    tool = _make_tool(
        h_min=170,
        h_max=10,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    outputs = _run(tool, VisionImage(image))
    assert outputs["results"][0].pixels == 400
    assert outputs["output image"].data.shape == image.shape


def test_input_guards_report_errors_and_reset_outputs():
    tool = _make_tool()
    tool.run()
    assert tool.last_error == "Input image is missing"
    assert tool.outputs["output image"] is None
    assert tool.outputs["binary mask"] is None
    assert tool.outputs["results"].Count == 0

    tool.inputs["input image"] = "not an image"
    tool.run()
    assert tool.last_error == "Input image is not a valid image"

    tool.inputs["input image"] = VisionImage(
        np.zeros((10, 10, 3), np.float32)
    )
    tool.run()
    assert tool.last_error == "Color Range requires an 8-bit image"

    tool.inputs["input image"] = VisionImage(
        np.zeros((10, 10, 2), np.uint8)
    )
    tool.run()
    assert tool.last_error == "Color Range requires a 1-, 3- or 4-channel image"


def test_defaults_select_every_color_and_survive_serialization():
    image = np.zeros((20, 20, 3), np.uint8)
    image[:, :10] = (0, 0, 255)
    image[:, 10:] = (0, 255, 0)
    tool = _make_tool()
    outputs = _run(tool, VisionImage(image))
    assert outputs["results"][0].pixels == 400
    assert outputs["results"][0].coverage == pytest.approx(1.0)

    tool.params.update(
        {
            "h_min": 170,
            "h_max": 10,
            "blur_kernel": 5,
            "open_kernel": 3,
            "close_kernel": 7,
            "morph_shape": "Cross",
            "invert": True,
            "show_bbox": False,
        }
    )
    data = tool.serialize()
    restored = ColorRange("restored")
    restored.deserialize(data)
    for key in (
        "h_min",
        "h_max",
        "blur_kernel",
        "open_kernel",
        "close_kernel",
        "morph_shape",
        "invert",
        "show_bbox",
    ):
        assert restored.params[key] == tool.params[key]
