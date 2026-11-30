"""Histogram statistics: integer images use the histogram directly."""

import numpy as np
import pytest

from falcocv.core.vision_image import VisionImage
from falcocv.tools.histogram.logic import HistogramTool


def _stats(arrays, bin_mode="Auto"):
    tool = HistogramTool()
    tool.params["enable_output_image"] = False
    tool.params["bin_mode"] = bin_mode
    tool.inputs["input image"] = VisionImage(arrays)
    tool.run()
    result = tool.outputs["results"][0]
    return (
        result.mean,
        result.std_dev,
        result.min_val,
        result.max_val,
        result.median_val,
        result.bins,
    )


@pytest.mark.parametrize(
    "dtype, high",
    [(np.uint8, 255), (np.uint16, 65535)],
    ids=["uint8", "uint16"],
)
def test_integer_stats_match_the_image(dtype, high):
    rng = np.random.default_rng(0)
    image = rng.integers(0, high + 1, (400, 500), dtype=dtype)

    mean, std, low, top, _median, bins = _stats(image)

    assert mean == pytest.approx(float(np.mean(image)), abs=1e-9)
    assert std == pytest.approx(float(np.std(image)), abs=1e-9)
    assert low == int(np.min(image))
    assert top == int(np.max(image))
    assert bins == (256 if dtype == np.uint8 else 65536)


def test_float_stats_ignore_nan():
    rng = np.random.default_rng(1)
    depth = rng.uniform(0.0, 5000.0, (300, 400)).astype(np.float32)
    depth[::11, ::13] = np.nan

    mean, std, low, top, _median, _bins = _stats(depth)
    finite = depth[np.isfinite(depth)]

    assert mean == pytest.approx(float(np.mean(finite)), abs=0.0)
    assert std == pytest.approx(float(np.std(finite)), abs=0.0)
    # HistogramResult exposes min/max as integers; the float values are only
    # used internally by the plot.
    assert low == int(np.min(finite))
    assert top == int(np.max(finite))


def test_fixed_mode_still_uses_the_full_image_stats():
    image = np.array([[0, 1000, 60000]], dtype=np.uint16)

    _mean, _std, low, top, _median, bins = _stats(image, bin_mode="Fixed")

    assert low == 0
    assert top == 60000
    assert bins == 256


def test_empty_float_image_reports_zeroes():
    image = np.full((8, 8), np.nan, dtype=np.float32)

    mean, std, low, top, _median, _bins = _stats(image)

    assert mean == 0.0
    assert std == 0.0
    assert low == 0.0
    assert top == 0.0
