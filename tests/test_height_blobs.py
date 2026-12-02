"""Height Blobs 3D: segmentation, offsets, ordering and watershed."""

import cv2
import numpy as np
import pytest

from falcocv.core.plane_fit import PlaneModel
from falcocv.core.vision_image import VisionImage
from falcocv.tools.height_blobs.logic import HeightBlobs3D

WIDTH = 160
HEIGHT = 120
BASE_Z = 20.0


def _plane(z=BASE_Z):
    return PlaneModel(
        normal=(0.0, 0.0, 1.0),
        distance=z,
        center=(0.0, 0.0, z),
    )


def _disc(depth, cx, cy, radius, z):
    mask = np.zeros(depth.shape, dtype=np.uint8)
    cv2.circle(mask, (int(cx), int(cy)), int(radius), 1, -1)
    depth[mask > 0] = z


def _tool(depth, plane=None, calib=(1.0, 1.0, 1.0, 0.0), fixture=None, roi=None, **params):
    image = VisionImage(
        depth,
        scale_x=calib[0],
        scale_y=calib[1],
        scale_z=calib[2],
        offset_z=calib[3],
    )
    if fixture is not None:
        image.apply_fixture(*fixture)
    tool = HeightBlobs3D()
    tool.set_input("input image", image)
    tool.set_input("reference plane", plane or _plane())
    tool.params["rois"] = [
        {"roi": list(roi or [0.0, 0.0, float(WIDTH), float(HEIGHT), 0.0]),
         "z_min": 0.0, "z_max": 1.0}
    ]
    for key, value in params.items():
        tool.params[key] = value
    tool.run()
    return tool


def test_eight_pins_are_detected():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    for index in range(8):
        _disc(depth, 30 + index * 12, 60, 2, BASE_Z + 2.0)

    tool = _tool(depth)
    assert tool.last_error is None
    features = tool.outputs["results"]
    assert len(features) == 8
    assert tool.outputs["count"] == 8
    for feature in features:
        assert feature.h == pytest.approx(2.0, abs=0.15)
        assert feature.area_px > 0
        assert feature.touches_border is False


def test_features_are_sorted_along_x():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    for index in (5, 1, 6, 2):
        _disc(depth, 20 + index * 15, 60, 3, BASE_Z + 1.5)

    tool = _tool(depth, sort_mode="x")
    x_values = [feature.x for feature in tool.outputs["results"]]
    assert x_values == sorted(x_values)
    assert [feature.index for feature in tool.outputs["results"]] == list(
        range(len(x_values))
    )


def test_negative_plane_offset_measures_pins_below_the_plane():
    # Only the pins return depth (the body does not), so the measurement is
    # dominated by the pins and not by the surrounding surface.
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for index in range(4):
        _disc(depth, 40 + index * 15, 60, 3, BASE_Z - 2.0)

    tool = _tool(depth)
    assert tool.outputs["results"] is not None
    assert len(tool.outputs["results"]) == 0
    assert tool.outputs["count"] == 0
    assert tool.outputs["warnings"]
    assert "plane_offset" in tool.outputs["warnings"][0]

    tool = _tool(depth, plane_offset=-2.6)
    features = tool.outputs["results"]
    assert len(features) == 4
    for feature in features:
        assert feature.h == pytest.approx(0.6, abs=0.05)


def test_plane_offset_moves_the_measured_height():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 3.0)

    plain = _tool(depth)
    shifted = _tool(depth, plane_offset=0.5)
    assert plain.outputs["results"][0].h == pytest.approx(3.0, abs=0.05)
    assert shifted.outputs["results"][0].h == pytest.approx(2.5, abs=0.05)


def test_tiny_and_large_blobs_are_both_detected():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 40, 60, 1, BASE_Z + 2.0)     # ~5 px
    _disc(depth, 100, 60, 10, BASE_Z + 2.0)   # ~300 px

    tool = _tool(depth, min_points=1, close_px=1, open_px=0)
    areas = sorted(feature.area_px for feature in tool.outputs["results"])
    assert len(areas) == 2
    assert areas[0] < 20
    assert areas[1] > 200


def test_watershed_splits_touching_pins():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 70, 60, 5, BASE_Z + 2.0)
    _disc(depth, 80, 60, 5, BASE_Z + 2.0)

    merged = _tool(depth, min_points=1, close_px=0)
    assert len(merged.outputs["results"]) == 1

    split = _tool(
        depth, min_points=1, close_px=0, watershed=True,
        watershed_erode_px=2,
    )
    assert len(split.outputs["results"]) == 2


def test_direction_below_measures_pins_under_the_plane():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    for index in range(4):
        _disc(depth, 40 + index * 15, 60, 3, BASE_Z - 2.0)

    tool = _tool(depth, direction="below")
    features = tool.outputs["results"]
    assert len(features) == 4
    for feature in features:
        assert feature.h == pytest.approx(-2.0, abs=0.05)


def test_below_tip_is_the_deepest_point():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    # A pin whose left half is 2 mm deep and right half 4 mm deep.
    depth[50:70, 60:70] = BASE_Z - 2.0
    depth[50:70, 70:80] = BASE_Z - 4.0

    tool = _tool(
        depth, direction="below", close_px=1, open_px=0, sort_mode="none"
    )
    features = tool.outputs["results"]
    assert len(features) == 1
    feature = features[0]
    assert feature.h == pytest.approx(-4.0, abs=0.1)


def test_warning_mentions_the_direction():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 80, 60, 3, BASE_Z + 2.0)   # above the plane

    tool = _tool(depth, direction="below")
    warnings = tool.outputs.get("warnings") or []
    assert warnings
    assert "below" in warnings[0]
    assert "above" in warnings[0]


def test_features_are_published_as_world_points():
    from falcocv.core.overlay_layer import OverlayType

    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    for index in range(3):
        _disc(depth, 50 + index * 20, 60, 3, BASE_Z + 2.0)

    tool = _tool(depth)
    output = tool.outputs["output image"]
    layer = output.get_overlay_layer("default")
    world = [
        element for element in layer.elements
        if element.element_type == OverlayType.WORLD_POINTS
    ]
    assert len(world) == 1
    points = world[0].data["world_points"]
    assert len(points) == 3


def test_missing_plane_uses_capture_zero_plane():
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, 2.0)

    image = VisionImage(
        depth, scale_x=1.0, scale_y=1.0, scale_z=1.0, offset_z=20.0
    )
    tool = HeightBlobs3D()
    tool.set_input("input image", image)
    tool.set_input("reference plane", None)
    tool.params["rois"] = [
        {"roi": [0.0, 0.0, float(WIDTH), float(HEIGHT), 0.0],
         "z_min": 0.0, "z_max": 1.0}
    ]
    tool.run()

    assert tool.last_error is None
    assert tool.outputs["count"] == 1
    assert tool.outputs["results"][0].h == pytest.approx(2.0, abs=0.1)
    assert any("capture zero" in warning for warning in tool.outputs["warnings"])


def test_height_blobs_prefix_is_3dbl():
    from falcocv.core.tool_registry import get_registration_by_class

    assert get_registration_by_class(HeightBlobs3D).prefix == "[3DBL]"


def test_binary_mask_matches_the_detected_pins():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 40, 60, 3, BASE_Z + 2.0)

    tool = _tool(depth)
    mask = tool.outputs["binary mask"]
    assert mask is not None
    assert int(np.count_nonzero(mask.data)) > 0


def _overlay_tool(**params):
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 60, 60, 4, BASE_Z + 2.0)
    image = VisionImage(
        depth, scale_x=1.0, scale_y=1.0, scale_z=1.0, offset_z=0.0
    )
    tool = HeightBlobs3D()
    tool.set_input("input image", image)
    tool.set_input("reference plane", _plane())
    tool.params["rois"] = [
        {"roi": [10.0, 10.0, 100.0, 80.0, 0.0],
         "z_min": 0.0, "z_max": 1.0}
    ]
    for key, value in params.items():
        tool.params[key] = value
    tool.run()
    return tool


def _blob_overlays(tool, element_type=None):
    from falcocv.core.overlay_layer import OverlayType

    layer = tool.outputs["output image"].get_overlay_layer("default")
    elements = [
        element for element in layer.elements
        if element.source_tool == tool.name
    ]
    if element_type is not None:
        elements = [
            element for element in elements
            if element.element_type == element_type
        ]
    return elements


def test_overlay_visibility_options_filter_elements():
    from falcocv.core.overlay_layer import OverlayType

    baseline = _overlay_tool()
    types = {element.element_type for element in _blob_overlays(baseline)}
    assert {
        OverlayType.ROI,
        OverlayType.CONTOUR,
        OverlayType.POINT,
        OverlayType.TEXT,
        OverlayType.WORLD_POINTS,
    } <= types

    no_roi = _overlay_tool(show_search_roi=False)
    assert not _blob_overlays(no_roi, OverlayType.ROI)
    assert _blob_overlays(no_roi, OverlayType.CONTOUR)

    no_contours = _overlay_tool(show_contours=False)
    assert not _blob_overlays(no_contours, OverlayType.CONTOUR)
    assert _blob_overlays(no_contours, OverlayType.TEXT)

    no_centroids = _overlay_tool(show_centroids=False)
    assert not _blob_overlays(no_centroids, OverlayType.POINT)
    assert not _blob_overlays(no_centroids, OverlayType.WORLD_POINTS)

    no_labels = _overlay_tool(show_labels=False)
    assert not _blob_overlays(no_labels, OverlayType.TEXT)
    assert _blob_overlays(no_labels, OverlayType.CONTOUR)

    no_overlays = _overlay_tool(show_overlays=False)
    assert _blob_overlays(no_overlays) == []


def test_xy_are_calibrated_world_coordinates():
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)
    plane = _plane(BASE_Z)

    tool = _tool(depth, plane=plane, calib=(0.5, 2.0, 1.0, 0.0))
    feature = tool.outputs["results"][0]

    assert feature.x == pytest.approx((WIDTH - 1 - 80) * 0.5, abs=1.0)
    assert feature.y == pytest.approx(60 * 2.0, abs=2.0)
    assert feature.z == pytest.approx(BASE_Z + 2.0, abs=0.1)
    assert feature.h == pytest.approx(2.0, abs=0.1)


def test_fixture_translates_xy_in_mm():
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)

    tool = _tool(depth, fixture=(30.0, 40.0, 0.0))
    feature = tool.outputs["results"][0]

    expected_x = 30.0 - 80.0
    expected_y = 60.0 - 40.0
    assert feature.x == pytest.approx(expected_x, abs=1.0)
    assert feature.y == pytest.approx(expected_y, abs=1.0)
    assert feature.z == pytest.approx(BASE_Z + 2.0, abs=0.1)


def test_fixture_rotates_xy_in_mm_and_leaves_z():
    import math

    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)

    fixture = (30.0, 40.0, 30.0)
    # Disc image center (80,60) in world deltas from the fixture origin.
    radians = math.radians(fixture[2])
    dx, dy = fixture[0] - 80.0, 60.0 - fixture[1]
    expected_x = math.cos(radians) * dx - math.sin(radians) * dy
    expected_y = math.sin(radians) * dx + math.cos(radians) * dy
    # ROI is expressed in fixture/image coordinates (right/down).
    roi_dx, roi_dy = 80.0 - fixture[0], 60.0 - fixture[1]
    roi_x = math.cos(radians) * roi_dx + math.sin(radians) * roi_dy
    roi_y = -math.sin(radians) * roi_dx + math.cos(radians) * roi_dy
    roi = [roi_x - 10.0, roi_y - 10.0, 20.0, 20.0, 0.0]

    tool = _tool(depth, fixture=fixture, roi=roi)
    feature = tool.outputs["results"][0]

    assert feature.x == pytest.approx(expected_x, abs=1.0)
    assert feature.y == pytest.approx(expected_y, abs=1.0)
    assert feature.z == pytest.approx(BASE_Z + 2.0, abs=0.1)


def test_roi_does_not_change_the_coordinate_origin():
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)

    full = _tool(depth)
    cropped = _tool(depth, roi=[45.0, 35.0, 70.0, 50.0, 0.0])

    a = full.outputs["results"][0]
    b = cropped.outputs["results"][0]
    assert a.x == pytest.approx(b.x, abs=1.0)
    assert a.y == pytest.approx(b.y, abs=1.0)
    assert a.z == pytest.approx(b.z, abs=0.1)
    assert a.h == pytest.approx(b.h, abs=0.1)


def test_tilted_plane_does_not_project_xy():
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)

    flat = _plane(BASE_Z)
    normal = np.array([0.3, 0.1, 1.0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    pin = np.array(
        [WIDTH - 1 - 80.0, 60.0, BASE_Z + 2.0], dtype=np.float64
    )
    tilted = PlaneModel(
        normal=tuple(normal.tolist()),
        distance=float(normal @ pin - 2.0),
        center=tuple(pin.tolist()),
    )

    a = _tool(
        depth, plane=flat, tip_band=1e6, centroid_mode="tip"
    ).outputs["results"][0]
    b = _tool(
        depth, plane=tilted, tip_band=1e6, centroid_mode="tip"
    ).outputs["results"][0]

    assert a.x == pytest.approx(b.x, abs=1.0)
    assert a.y == pytest.approx(b.y, abs=1.0)
    assert a.h == pytest.approx(2.0, abs=0.1)
    assert b.h == pytest.approx(2.0, abs=0.1)


def test_3d_tip_overlay_uses_camera_world_with_fixture():
    from falcocv.core.overlay_layer import OverlayType

    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z + 2.0)

    tool = _tool(depth, fixture=(30.0, 40.0, 0.0))
    feature = tool.outputs["results"][0]
    assert feature.x == pytest.approx(-50.0, abs=1.0)
    assert feature.y == pytest.approx(20.0, abs=1.0)

    layer = tool.outputs["output image"].get_overlay_layer("default")
    tips = [
        element for element in layer.elements
        if element.element_type == OverlayType.WORLD_POINTS
        and element.ref_id == "blob_tips"
    ]
    assert len(tips) == 1
    point = tips[0].data["world_points"][0]
    assert point[0] == pytest.approx(WIDTH - 1 - 80.0, abs=1.0)
    assert point[1] == pytest.approx(60.0, abs=1.0)
    assert point[2] == pytest.approx(BASE_Z + 2.0, abs=0.1)


def _asymmetric_blob():
    """Large low plateau, thin bridge and a pointed cone at (90, 60)."""
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    depth[40:80, 30:70] = BASE_Z + 2.0
    depth[55:65, 70:82] = BASE_Z + 2.0
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    radius = np.hypot(xx - 90.0, yy - 60.0)
    cone = radius <= 8.0
    depth[cone] = BASE_Z + 2.0 + 2.0 * (1.0 - radius[cone] / 8.0)
    return depth


def test_default_result_is_the_blob_centroid_and_max_height():
    depth = _asymmetric_blob()
    tool = _tool(depth, close_px=0, open_px=0, sort_mode="none")
    features = tool.outputs["results"]
    assert len(features) == 1
    feature = features[0]

    mask = depth > BASE_Z + 0.01
    rows, cols = np.nonzero(mask)
    expected_x = float((WIDTH - 1 - cols).mean())
    expected_y = float(rows.mean())
    expected_z = float(depth[mask].mean())

    assert feature.x == pytest.approx(expected_x, abs=1e-6)
    assert feature.y == pytest.approx(expected_y, abs=1e-6)
    assert feature.z == pytest.approx(expected_z, abs=1e-4)
    assert feature.height_max == pytest.approx(4.0, abs=1e-6)
    assert feature.h == pytest.approx(feature.height_max, abs=1e-12)


def test_tip_mode_restores_the_band_centroid():
    depth = _asymmetric_blob()
    blob = _tool(
        depth, close_px=0, open_px=0, sort_mode="none"
    ).outputs["results"][0]
    tip = _tool(
        depth,
        centroid_mode="tip",
        tip_band=0.5,
        close_px=0,
        open_px=0,
        sort_mode="none",
    ).outputs["results"][0]

    assert tip.height_max == pytest.approx(blob.height_max, abs=1e-6)
    assert tip.h < tip.height_max - 0.05
    assert abs(tip.x - blob.x) > 10.0
    assert tip.x == pytest.approx(WIDTH - 1 - 90.0, abs=1.5)
    assert tip.y == pytest.approx(60.0, abs=1.0)


def test_blob_mode_ignores_tip_band():
    depth = _asymmetric_blob()
    narrow = _tool(
        depth, tip_band=0.0, close_px=0, open_px=0, sort_mode="none"
    ).outputs["results"][0]
    wide = _tool(
        depth, tip_band=1.0, close_px=0, open_px=0, sort_mode="none"
    ).outputs["results"][0]

    assert (narrow.x, narrow.y, narrow.z, narrow.h) == (
        wide.x, wide.y, wide.z, wide.h
    )


def test_blob_mode_below_reports_the_signed_maximum():
    depth = np.full((HEIGHT, WIDTH), BASE_Z, dtype=np.float32)
    _disc(depth, 80, 60, 4, BASE_Z - 2.0)

    tool = _tool(depth, direction="below", close_px=0, open_px=0)
    feature = tool.outputs["results"][0]

    assert feature.height_max == pytest.approx(2.0, abs=1e-6)
    assert feature.h == pytest.approx(-2.0, abs=1e-6)
    assert feature.h == pytest.approx(-feature.height_max, abs=1e-12)
