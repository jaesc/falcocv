"""Batch A optimisations must match the previous implementation bit for bit."""

import cv2
import numpy as np
import pytest

from falcocv.core.pointcloud_utils import ensure_pointcloud_data
from falcocv.core.vision_image import VisionImage
from falcocv.tools.filters.logic import apply_filter
from falcocv.tools.image_calculator.logic import _apply_op

RNG = np.random.default_rng(20261130)


def _image(shape=(64, 96, 3)):
    return RNG.integers(0, 256, shape, dtype=np.uint8)


def _old_add(a, b):
    return np.clip(
        a.astype(np.float64) + b.astype(np.float64), 0, 255
    ).astype(np.uint8)


def _old_subtract(a, b):
    return np.clip(
        a.astype(np.float64) - b.astype(np.float64), 0, 255
    ).astype(np.uint8)


def _old_abs_diff(a, b):
    return np.clip(
        np.abs(a.astype(np.float64) - b.astype(np.float64)), 0, 255
    ).astype(np.uint8)


def _old_multiply(a, b):
    return np.clip(
        a.astype(np.float64) * b.astype(np.float64) / 255.0, 0, 255
    ).astype(np.uint8)


@pytest.mark.parametrize("shape", [(64, 96), (64, 96, 3)])
@pytest.mark.parametrize(
    "op_type, reference",
    [
        ("add", _old_add),
        ("subtract", _old_subtract),
        ("abs_diff", _old_abs_diff),
        ("multiply", _old_multiply),
    ],
)
def test_binary_operations_are_bitexact(shape, op_type, reference):
    a = _image(shape)
    b = _image(shape)
    expected = reference(a, b)
    assert np.array_equal(_apply_op(a, b, op_type, {}), expected)


def test_subtract_reverse_is_bitexact():
    a = _image()
    b = _image()
    expected = np.clip(
        b.astype(np.float64) - a.astype(np.float64), 0, 255
    ).astype(np.uint8)
    assert np.array_equal(
        _apply_op(a, b, "subtract", {"reverse": True}), expected
    )


@pytest.mark.parametrize("value", [0, 1, 17, 128, 255])
def test_add_constant_is_bitexact(value):
    a = _image()
    expected = np.clip(
        a.astype(np.int32) + value, 0, 255
    ).astype(np.uint8)
    assert np.array_equal(_apply_op(a, None, "add_constant", {"value": value}), expected)


@pytest.mark.parametrize("value", [0.0, 0.25, 1.0, 1.7, 3.5, 10.0])
def test_multiply_constant_is_bitexact(value):
    a = _image()
    expected = np.clip(
        a.astype(np.float64) * value, 0, 255
    ).astype(np.uint8)
    assert np.array_equal(
        _apply_op(a, None, "multiply_constant", {"value": value}), expected
    )


def test_saturated_edges_are_bitexact():
    a = np.array([[0, 255, 128, 1]], dtype=np.uint8)
    b = np.array([[255, 0, 128, 2]], dtype=np.uint8)
    for op_type, reference in (
        ("add", _old_add),
        ("subtract", _old_subtract),
        ("abs_diff", _old_abs_diff),
        ("multiply", _old_multiply),
    ):
        assert np.array_equal(
            _apply_op(a, b, op_type, {}), reference(a, b)
        ), op_type


# ── Filters: color conversion and Sobel ───────────────────────────────


def _old_color_conversion(img, mode):
    if mode == "gray":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if len(img.shape) < 3:
        return img
    b, g, r = cv2.split(img)
    if mode == "red":
        return cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)
    if mode == "green":
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if mode == "blue":
        return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    if mode == "hue":
        return cv2.cvtColor(h, cv2.COLOR_GRAY2BGR)
    if mode == "sat":
        return cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)
    if mode == "val":
        return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
    if mode == "lightness":
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        return cv2.cvtColor(hls[:, :, 1], cv2.COLOR_GRAY2BGR)
    return img


@pytest.mark.parametrize(
    "mode", ["red", "green", "blue", "hue", "sat", "val", "lightness"]
)
def test_color_conversion_is_bitexact(mode):
    img = _image()
    expected = _old_color_conversion(img, mode)
    actual = apply_filter(img, "color_conversion", {"mode": mode})
    assert np.array_equal(actual, expected), mode


def _old_sobel(img, mode, kernel_size):
    ks = max(1, int(kernel_size) | 1)
    ks = min(ks, 31)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if mode == "x":
        g = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ks)
    elif mode == "y":
        g = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ks)
    elif mode == "angle":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ks)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ks)
        g = np.degrees(np.arctan2(gy, gx))
    else:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ks)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ks)
        g = cv2.magnitude(gx, gy)
    if mode == "angle":
        g = cv2.normalize(g + 180, None, 0, 255, cv2.NORM_MINMAX)
    else:
        g = cv2.normalize(np.abs(g), None, 0, 255, cv2.NORM_MINMAX)
    g = g.astype(np.uint8)
    if img.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return g


@pytest.mark.parametrize("mode", ["x", "y", "magnitude", "angle"])
def test_sobel_is_bitexact(mode):
    img = _image()
    expected = _old_sobel(img, mode, 3)
    actual = apply_filter(
        img, "sobel", {"mode": mode, "kernel_size": 3}
    )
    assert np.array_equal(actual, expected), mode


def test_blob_detector_does_not_mutate_a_grayscale_input():
    from falcocv.tools.blob_detector.logic import BlobDetector

    image = np.zeros((80, 100), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (40, 40), 255, -1)
    before = image.copy()

    tool = BlobDetector()
    tool.inputs["input image"] = VisionImage(image)
    tool.params["min_results"] = 0
    tool.run()

    assert np.array_equal(image, before)
    assert tool.outputs["count"] == 1
    assert tool.outputs["binary mask"] is not None


# ── Point cloud: bbox filled by the kernel ────────────────────────────

def test_ensure_pointcloud_data_exposes_the_kernel_bbox():
    depth = RNG.uniform(1.0, 10.0, (40, 50)).astype(np.float32)
    image = VisionImage(
        depth, scale_x=0.1, scale_y=0.2, scale_z=0.5, offset_z=-1.0
    )
    assert ensure_pointcloud_data(image, target_points=1000)

    points = image._3d_data["points"]
    low = points.min(axis=0)
    high = points.max(axis=0)
    assert np.allclose(
        image._3d_data["bbox_center"], (low + high) * 0.5
    )
    assert np.allclose(image._3d_data["bbox_size"], high - low)
