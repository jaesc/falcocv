"""Image Transform: warping, point pairs, fixture, overlays and 3D."""

import math

import cv2
import numpy as np
import pytest

from falcocv.core.overlay_layer import OverlayType
from falcocv.core.pointcloud_utils import ensure_pointcloud_data
from falcocv.core.vision_image import VisionImage
from falcocv.tools.image_transform.logic import (
    ImageTransform,
    _make_pair,
    compute_transform,
    resolve_point_ref,
)


def _make_tool(**params):
    tool = ImageTransform()
    tool.params.update(params)
    return tool


def _run(tool, image):
    tool.inputs["input image"] = image
    tool.run()
    return tool.outputs["output image"]


def _static_ref(x, y, space="Image"):
    return {
        "mode": "Static",
        "x": float(x),
        "y": float(y),
        "space": space,
        "source_tool": "",
        "ref_id": "",
        "type": "POINT",
        "match_index": 0,
    }


def _dynamic_ref(source_tool, ref_id, type_name="POINT", match_index=0):
    return {
        "mode": "Dynamic",
        "x": 0.0,
        "y": 0.0,
        "space": "Image",
        "source_tool": source_tool,
        "ref_id": ref_id,
        "type": type_name,
        "match_index": match_index,
    }


def _pair(source, dest):
    return {"source": source, "dest": dest}


def test_rotate_90_same_size_matches_opencv_clockwise():
    image = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    tool = _make_tool(
        mode="Rotate",
        angle=90.0,
        output_size="Same as Input",
        interpolation="Nearest",
    )
    out = _run(tool, VisionImage(image))

    assert tool.last_error is None
    assert np.array_equal(
        out.data, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    )


def test_rotate_auto_rectangular_matches_opencv():
    image = np.arange(8, dtype=np.uint8).reshape(2, 4)
    tool = _make_tool(
        mode="Rotate",
        angle=90.0,
        output_size="Auto Bounding Box",
        interpolation="Nearest",
    )
    out = _run(tool, VisionImage(image))

    expected = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    assert out.data.shape == expected.shape
    assert np.array_equal(out.data, expected)


def test_rotate_custom_centers_content_in_canvas():
    image = np.ones((3, 3), np.uint8)
    tool = _make_tool(
        mode="Rotate",
        angle=0.0,
        output_size="Custom",
        output_width=7,
        output_height=7,
        interpolation="Nearest",
        border_value=0.0,
    )
    out = _run(tool, VisionImage(image)).data

    expected = np.zeros((7, 7), np.uint8)
    expected[2:5, 2:5] = 1
    assert np.array_equal(out, expected)


def test_scale_auto_3x_impulse_and_shapes():
    image = np.zeros((3, 3), np.uint8)
    image[1, 1] = 255
    tool = _make_tool(
        mode="Scale",
        scale_x=3.0,
        scale_y=3.0,
        output_size="Auto Bounding Box",
        interpolation="Nearest",
    )
    out = _run(tool, VisionImage(image)).data

    assert out.shape == (9, 9)
    expected = np.zeros((9, 9), np.uint8)
    expected[3:6, 3:6] = 255
    assert np.array_equal(out, expected)


def test_scale_rejects_zero_factor():
    tool = _make_tool(mode="Scale", scale_x=1.0, scale_y=0.0)
    out = _run(tool, VisionImage(np.zeros((4, 4), np.uint8)))
    assert out is None
    assert "non-zero" in tool.last_error


def test_translate_border_modes_and_constant_value():
    image = np.array([[1, 2], [3, 4]], np.uint8)
    constant = _make_tool(
        mode="Translate",
        dx=1.0,
        dy=1.0,
        output_size="Same as Input",
        interpolation="Nearest",
        border_mode="Constant",
        border_value=99.0,
    )
    out = _run(constant, VisionImage(image)).data
    assert np.array_equal(
        out,
        np.array([[99, 99], [99, 1]], np.uint8),
    )

    replicate = _make_tool(
        mode="Translate",
        dx=1.0,
        dy=1.0,
        output_size="Same as Input",
        interpolation="Nearest",
        border_mode="Replicate",
    )
    out = _run(replicate, VisionImage(image)).data
    assert np.array_equal(out, np.ones((2, 2), np.uint8))

    custom = _make_tool(
        mode="Translate",
        dx=1.0,
        dy=1.0,
        output_size="Custom",
        output_width=3,
        output_height=3,
        interpolation="Nearest",
        border_mode="Constant",
        border_value=7.0,
    )
    out = _run(custom, VisionImage(image)).data
    assert np.array_equal(
        out,
        np.array(
            [[7, 7, 7], [7, 1, 2], [7, 3, 4]],
            np.uint8,
        ),
    )


def test_translate_rejects_auto_output_size():
    tool = _make_tool(
        mode="Translate", dx=1.0, output_size="Auto Bounding Box"
    )
    out = _run(tool, VisionImage(np.zeros((4, 4), np.uint8)))
    assert out is None
    assert "Auto Bounding Box is not supported" in tool.last_error


def test_affine_static_point_pairs_translate_image():
    image = np.zeros((5, 6, 3), np.uint8)
    image[2, 2] = (255, 0, 0)
    pairs = [
        _make_pair(
            _static_ref(sx, sy, "Image"),
            _static_ref(sx + 2, sy + 1, "Image"),
        )
        for sx, sy in [(0, 0), (1, 0), (0, 1)]
    ]
    tool = _make_tool(
        mode="Affine",
        affine_pairs=pairs,
        output_size="Same as Input",
        interpolation="Nearest",
        border_mode="Constant",
    )
    out = _run(tool, VisionImage(image)).data

    assert out.shape == image.shape
    nonzero = np.argwhere(out[..., 0] > 0)
    assert nonzero.tolist() == [[3, 4]]


def test_static_fixture_point_resolution_uses_fixture_once():
    vision = VisionImage(np.zeros((80, 100, 3), np.uint8), x=10.0, y=20.0, angle=30.0)
    fixture_ref = _static_ref(5.0, 3.0, "Fixture")
    resolved = resolve_point_ref(vision, fixture_ref, "test point")
    assert resolved == pytest.approx((10.0 + 5.0 * math.cos(math.radians(30)) - 3.0 * math.sin(math.radians(30)),
                                     20.0 + 5.0 * math.sin(math.radians(30)) + 3.0 * math.cos(math.radians(30))))

    image_ref = _static_ref(5.0, 3.0, "Image")
    assert resolve_point_ref(vision, image_ref, "image point") == (5.0, 3.0)


def test_dynamic_points_work_on_both_sides_and_missing_point_errors():
    vision = VisionImage(np.zeros((80, 100, 3), np.uint8), x=10.0, y=20.0, angle=30.0)
    layer = vision.get_overlay_layer("default", source_tool="Blob Detector")
    for index, point in enumerate([(40.0, 50.0), (50.0, 50.0), (40.0, 60.0)]):
        layer.add_point(point, ref_id=f"blob_{index}")
    expected = [
        tuple(vision.fixture_to_image([fx, fy, 0.0, 0.0, 0.0])[:2])
        for fx, fy in [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]
    ]

    # Dynamic source -> static Fixture destination.
    pairs = [
        _make_pair(
            _dynamic_ref("Blob Detector", f"blob_{index}"),
            _static_ref(fx, fy, "Fixture"),
        )
        for index, (fx, fy) in enumerate([(0, 0), (10, 0), (0, 10)])
    ]
    params = {
        "mode": "Affine",
        "affine_pairs": pairs,
        "output_size": "Same as Input",
    }
    H, out_shape, is_persp = compute_transform(vision, params)
    assert out_shape == (80, 100)
    assert is_persp is False
    source = np.array(
        [[40.0, 50.0], [50.0, 50.0], [40.0, 60.0]], dtype=np.float64
    )
    dest = np.array(expected, dtype=np.float64)
    mapped = np.array([H @ [x, y, 1.0] for x, y in source])
    mapped = mapped[:, :2] / mapped[:, 2:3]
    assert mapped == pytest.approx(dest, abs=1e-4)

    # Static Image source -> Dynamic destination is symmetric.
    pairs2 = [
        _make_pair(
            _static_ref(sx, sy, "Image"),
            _dynamic_ref("Blob Detector", f"blob_{index}"),
        )
        for index, (sx, sy) in enumerate([(0, 0), (10, 0), (0, 10)])
    ]
    H2, _, _ = compute_transform(
        vision,
        {"mode": "Affine", "affine_pairs": pairs2, "output_size": "Same as Input"},
    )
    mapped2 = np.array(
        [H2 @ [x, y, 1.0] for x, y in [(0, 0), (10, 0), (0, 10)]]
    )
    mapped2 = mapped2[:, :2] / mapped2[:, 2:3]
    assert mapped2 == pytest.approx(
        np.array([[40.0, 50.0], [50.0, 50.0], [40.0, 60.0]]), abs=1e-4
    )

    missing = _make_tool(
        mode="Affine",
        affine_pairs=[
            _make_pair(
                _dynamic_ref("Blob Detector", "missing"),
                _static_ref(0, 0, "Image"),
            ),
            _make_pair(_static_ref(1, 0), _static_ref(1, 0)),
            _make_pair(_static_ref(0, 1), _static_ref(0, 1)),
        ],
    )
    out = _run(missing, vision)
    assert out is None
    assert "dynamic point source not found" in missing.last_error


@pytest.mark.parametrize(
    "bad_pairs",
    [
        [
            _make_pair(_static_ref(0, 0), _static_ref(0, 0)),
            _make_pair(_static_ref(0, 0), _static_ref(1, 0)),
            _make_pair(_static_ref(0, 1), _static_ref(0, 1)),
        ],
        [
            _make_pair(_static_ref(0, 0), _static_ref(0, 0)),
            _make_pair(_static_ref(1, 1), _static_ref(1, 1)),
            _make_pair(_static_ref(2, 2), _static_ref(2, 2)),
        ],
    ],
)
def test_affine_degenerate_pairs_error(bad_pairs):
    tool = _make_tool(mode="Affine", affine_pairs=bad_pairs)
    out = _run(tool, VisionImage(np.zeros((10, 10), np.uint8)))
    assert out is None
    assert "degenerate" in tool.last_error


def test_perspective_point_pairs_rectify_to_custom_canvas():
    image = np.zeros((8, 10, 3), np.uint8)
    image[1, 1] = (0, 255, 0)
    src = [(1, 1), (8, 1), (8, 6), (1, 6)]
    dst = [(0, 0), (9, 0), (9, 4), (0, 4)]
    pairs = [
        _make_pair(_static_ref(sx, sy), _static_ref(dx, dy))
        for (sx, sy), (dx, dy) in zip(src, dst)
    ]
    tool = _make_tool(
        mode="Perspective",
        perspective_pairs=pairs,
        output_size="Custom",
        output_width=10,
        output_height=5,
        interpolation="Nearest",
        border_mode="Constant",
    )
    out = _run(tool, VisionImage(image))
    assert tool.last_error is None
    assert out.data.shape == (5, 10, 3)
    assert tuple(out.data[0, 0]) == (0, 255, 0)

    H, shape, is_persp = compute_transform(
        VisionImage(np.zeros((8, 10), np.uint8)),
        {
            "mode": "Perspective",
            "perspective_pairs": pairs,
            "output_size": "Custom",
            "output_width": 10,
            "output_height": 5,
        },
    )
    assert is_persp is True
    assert shape == (5, 10)
    mapped = np.array([H @ [x, y, 1.0] for x, y in src])
    mapped = mapped[:, :2] / mapped[:, 2:3]
    assert mapped == pytest.approx(np.asarray(dst, dtype=float), abs=1e-4)


def test_perspective_collinear_destination_errors():
    pairs = [
        _make_pair(_static_ref(x, y), _static_ref(x * 2, 0))
        for x, y in [(0, 0), (1, 0), (2, 0), (0, 1)]
    ]
    tool = _make_tool(
        mode="Perspective",
        perspective_pairs=pairs,
        output_size="Same as Input",
    )
    out = _run(tool, VisionImage(np.zeros((20, 20), np.uint8)))
    assert out is None
    assert "degenerate" in tool.last_error


def test_fixture_pose_is_transformed_with_identity_checks():
    vision = VisionImage(
        np.zeros((5, 5, 3), np.uint8), x=2.0, y=1.0, angle=30.0
    )
    translated = _run(
        _make_tool(mode="Translate", dx=3.0, dy=-2.0),
        vision,
    )
    assert (translated.x, translated.y) == pytest.approx((5.0, -1.0))
    assert translated.angle == pytest.approx(30.0)

    rotated = _run(
        _make_tool(mode="Rotate", angle=90.0),
        VisionImage(np.zeros((5, 5, 3), np.uint8), x=2.0, y=1.0, angle=30.0),
    )
    assert (rotated.x, rotated.y) == pytest.approx((3.0, 2.0), abs=1e-5)
    assert rotated.angle == pytest.approx(120.0, abs=1e-5)


def test_identity_fast_path_returns_input_object_unchanged():
    vision = VisionImage(np.zeros((8, 8, 3), np.uint8))
    layer = vision.get_overlay_layer("default", source_tool="Upstream")
    layer.add_point((2.0, 3.0), ref_id="p0")
    tool = _make_tool(mode="Rotate", angle=0.0, output_size="Same as Input")
    out = _run(tool, vision)
    assert out is vision
    assert out.data is vision.data
    assert layer.elements[0].data["center"] == (2.0, 3.0)


def test_overlays_are_transformed_and_input_is_not_modified():
    image = np.zeros((50, 60, 3), np.uint8)
    vision = VisionImage(image)
    layer = vision.get_overlay_layer("default", source_tool="Upstream")
    layer.add_point((5.0, 6.0), ref_id="point")
    layer.add_line((1.0, 2.0), (10.0, 20.0), ref_id="line")
    layer.add_circle((15.0, 15.0), 5.0, ref_id="circle")
    layer.add_roi([10.0, 10.0, 20.0, 10.0, 0.0], ref_id="roi")
    layer.add_contour(
        [[1.0, 2.0], [4.0, 2.0], [4.0, 5.0]],
        ref_id="contour",
    )
    layer.add_polygon(
        [(2.0, 3.0), (6.0, 3.0), (6.0, 7.0)],
        ref_id="polygon",
    )
    layer.add_axes((20.0, 20.0), 30.0, 10.0, ref_id="axes")
    layer.add_text("hello", (7.0, 8.0))
    mask = np.zeros((4, 5), np.uint8)
    mask[1:3, 1:4] = 255
    layer.add_mask(
        mask,
        origin=(12.0, 13.0),
        color=(255, 255, 0),
        fill_alpha=0.4,
        ref_id="mask",
    )
    original_count = len(layer.elements)

    tool = _make_tool(mode="Translate", dx=5.0, dy=-2.0)
    out = _run(tool, vision)
    out_layer = out.overlay_layers["default"]
    by_ref = {elem.ref_id: elem for elem in out_layer.elements}

    assert len(layer.elements) == original_count
    assert layer.elements[0].data["center"] == (5.0, 6.0)

    assert by_ref["point"].data["center"] == pytest.approx((10.0, 4.0))
    assert by_ref["line"].data["start"] == pytest.approx((6.0, 0.0))
    assert by_ref["line"].data["end"] == pytest.approx((15.0, 18.0))
    assert by_ref["circle"].data["center"] == pytest.approx((20.0, 13.0))
    assert by_ref["circle"].data["radius"] == pytest.approx(5.0)
    assert by_ref["roi"].data["roi"] == pytest.approx(
        [15.0, 8.0, 20.0, 10.0, 0.0]
    )
    assert np.allclose(
        by_ref["contour"].data["contour"],
        [[6.0, 0.0], [9.0, 0.0], [9.0, 3.0]],
    )
    assert np.allclose(
        by_ref["polygon"].data["points"],
        [[7.0, 1.0], [11.0, 1.0], [11.0, 5.0]],
    )
    assert by_ref["axes"].data["center"] == pytest.approx((25.0, 18.0))
    assert by_ref["axes"].data["length"] == pytest.approx(10.0)
    assert by_ref["axes"].data["angle"] == pytest.approx(30.0)
    text = next(
        element for element in out_layer.elements
        if element.element_type == OverlayType.TEXT
    )
    assert text.data["position"] == pytest.approx((12.0, 6.0))
    assert by_ref["mask"].element_type == OverlayType.MASK
    assert by_ref["mask"].data["origin"] == pytest.approx((18.0, 12.0))
    assert np.array_equal(
        by_ref["mask"].data["mask"], mask[1:3, 1:4]
    )
    assert by_ref["mask"].data["fill_alpha"] == pytest.approx(0.4)


def test_non_similarity_transform_converts_roi_and_circle_to_polygons():
    vision = VisionImage(np.zeros((40, 40, 3), np.uint8))
    layer = vision.get_overlay_layer("default", source_tool="Upstream")
    layer.add_circle((20.0, 20.0), 5.0, ref_id="circle")
    layer.add_roi([10.0, 10.0, 20.0, 10.0, 15.0], ref_id="roi")
    tool = _make_tool(
        mode="Scale",
        scale_x=2.0,
        scale_y=1.0,
        output_size="Same as Input",
    )
    out = _run(tool, vision)
    elements = {e.ref_id: e for e in out.overlay_layers["default"].elements}
    assert elements["circle"].element_type == OverlayType.POLYGON
    assert len(elements["circle"].data["points"]) == 64
    assert elements["roi"].element_type == OverlayType.POLYGON
    assert len(elements["roi"].data["points"]) == 4


def test_color_range_mask_overlay_follows_image_transform():
    from falcocv.tools.color_range.logic import ColorRange

    image = np.zeros((60, 80, 3), np.uint8)
    image[20:40, 25:50] = (0, 255, 0)
    cr = ColorRange()
    cr.params.update(
        h_min=50,
        h_max=70,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    )
    cr.inputs["input image"] = VisionImage(image)
    cr.run()
    source = cr.outputs["output image"]
    source_mask_elem = next(
        elem for elem in source.overlay_layers["default"].elements
        if elem.element_type == OverlayType.MASK
    )
    src_rows, src_cols = np.nonzero(source_mask_elem.data["mask"])

    transform = _make_tool(mode="Translate", dx=4.0, dy=3.0)
    out = _run(transform, source)
    mask_elem = next(
        elem for elem in out.overlay_layers["default"].elements
        if elem.element_type == OverlayType.MASK
    )
    rows, cols = np.nonzero(mask_elem.data["mask"])
    ox, oy = mask_elem.data["origin"]
    expected_points = {
        (int(c + 4), int(r + 3)) for r, c in zip(src_rows, src_cols)
    }
    actual_points = {
        (int(c + ox), int(r + oy)) for r, c in zip(rows, cols)
    }
    assert actual_points == expected_points


def test_depth_dtype_nan_and_3d_cloud_regeneration():
    depth = np.ones((12, 14), np.float32) * 5.0
    depth[3, 3] = np.nan
    vision = VisionImage(
        depth,
        scale_x=0.5,
        scale_y=0.25,
        scale_z=0.1,
        offset_z=1.0,
    )
    ensure_pointcloud_data(vision, target_points=100)
    assert vision._3d_data is not None

    tool = _make_tool(
        mode="Translate",
        dx=1.0,
        dy=0.0,
        output_size="Same as Input",
        interpolation="Nearest",
        border_mode="Constant",
        border_value=0.0,
    )
    out = _run(tool, vision)

    assert out.data.dtype == np.float32
    assert out.data.shape == depth.shape
    assert np.isnan(out.data[3, 4])
    assert out.data[3, 0] == 0.0
    assert out._3d_data is not None
    assert out._3d_data is not vision._3d_data
    assert (out.scale_x, out.scale_y, out.scale_z, out.offset_z) == pytest.approx(
        (0.5, 0.25, 0.1, 1.0)
    )


def test_input_guards_and_output_size_validation():
    tool = _make_tool()
    tool.run()
    assert tool.last_error == "Input image is missing"
    assert tool.outputs["output image"] is None

    tool.inputs["input image"] = "not an image"
    tool.run()
    assert tool.last_error == "Input image is not a valid image"

    bad_size = _make_tool(
        mode="Translate",
        dx=1.0,
        output_size="Custom",
        output_width=0,
        output_height=10,
    )
    out = _run(bad_size, VisionImage(np.zeros((4, 4), np.uint8)))
    assert out is None
    assert "width and height must be positive" in bad_size.last_error


def test_serialization_roundtrip_keeps_point_pairs():
    tool = _make_tool(
        mode="Affine",
        affine_pairs=[
            _make_pair(
                _dynamic_ref("Blob Detector", "blob_0"),
                _static_ref(1.0, 2.0, "Fixture"),
            ),
            _make_pair(_static_ref(3, 4), _static_ref(5, 6)),
            _make_pair(_static_ref(7, 8), _static_ref(9, 10)),
        ],
        output_size="Custom",
        output_width=320,
        output_height=200,
    )
    data = tool.serialize()
    restored = ImageTransform("restored")
    restored.deserialize(data)
    assert restored.params["mode"] == "Affine"
    assert restored.params["output_size"] == "Custom"
    assert restored.params["affine_pairs"] == tool.params["affine_pairs"]
    assert restored.params["perspective_pairs"] == tool.params["perspective_pairs"]
