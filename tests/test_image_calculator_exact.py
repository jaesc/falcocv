"""Bit-exact regression tests for ImageCalculator fast operations."""

import numpy as np
import pytest

from falcocv.core.vision_image import VisionImage
from falcocv.tools.image_calculator.logic import ImageCalculatorTool


def _run(op_type, a, b, **params):
    tool = ImageCalculatorTool()
    tool.inputs["image_A"] = VisionImage(a)
    tool.inputs["image_B"] = VisionImage(b)
    op = {"enabled": True, "type": op_type, **params}
    tool.params["ops"] = [op]
    tool.run()
    assert tool.last_error is None
    return tool.outputs["output image"].data


def _all_pairs():
    values = np.arange(256, dtype=np.uint8)
    a = np.repeat(values, 256).reshape(256, 256)
    b = np.tile(values, 256).reshape(256, 256)
    return a, b


def test_multiply_is_bit_exact_for_every_uint8_pair():
    a, b = _all_pairs()
    expected = np.multiply(a, b, dtype=np.uint16)
    expected //= 255
    expected = expected.astype(np.uint8)

    out = _run("multiply", a, b)
    assert np.array_equal(out, expected)


def test_multiply_is_bit_exact_on_three_channels():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    expected = np.multiply(a, b, dtype=np.uint16)
    expected //= 255
    expected = expected.astype(np.uint8)

    assert np.array_equal(_run("multiply", a, b), expected)


@pytest.mark.parametrize("scale", [1.0, 2.35, 0.3])
@pytest.mark.parametrize("reverse", [False, True])
def test_divide_is_bit_exact_for_every_uint8_pair(scale, reverse):
    a, b = _all_pairs()
    epsilon = 1e-6
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    if reverse:
        expected = np.divide(b_f, a_f + epsilon)
    else:
        expected = np.divide(a_f, b_f + epsilon)
    expected = np.clip(expected * scale, 0, 255).astype(np.uint8)

    out = _run(
        "divide", a, b, scale=scale, reverse=reverse
    )
    assert np.array_equal(out, expected)


@pytest.mark.parametrize(
    ("alpha", "beta", "gamma"),
    [(0.5, 0.5, 0.0), (0.3, 0.7, 10.0), (1.5, -0.2, 255.0)],
)
def test_weighted_add_is_bit_exact_for_every_uint8_pair(
    alpha, beta, gamma
):
    a, b = _all_pairs()
    result = (
        a.astype(np.float64) * alpha
        + b.astype(np.float64) * beta
        + gamma
    )
    expected = np.clip(result, 0, 255).astype(np.uint8)

    out = _run(
        "weighted_add",
        a,
        b,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    assert np.array_equal(out, expected)
