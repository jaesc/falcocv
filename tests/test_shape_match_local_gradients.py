"""ShapeMatch local-gradient and pre-gate batch equivalence.

Batch C replaced the eager full-ROI float32 gradient pair with per-window
spatialGradient blocks (one-pixel halo) and scores every pre-gate proposal in
a single native call.  These tests pin both optimisations bit for bit against
the previous path.
"""

import numpy as np
import pytest

from falcocv.accuracy.synthetic import make_template
from falcocv.tools.shape_match.logic import ShapeMatch


def _trained():
    template = make_template()
    tool = ShapeMatch()
    tool.params["angle_start"] = -30.0
    tool.params["angle_end"] = 30.0
    tool._static_train_image = template.copy()
    tool.params["train_roi"] = [
        0,
        0,
        template.shape[1],
        template.shape[0],
        0,
    ]
    tool.train_pattern()
    return tool, template


@pytest.mark.parametrize(
    "rect",
    [
        (0, 0, 40, 30),
        (37, 21, 260, 190),
        (100, 100, 180, 150),
    ],
)
def test_gradient_block_matches_the_full_image(rect):
    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, (220, 320), dtype=np.uint8)
    full_gx, full_gy = ShapeMatch._gradient_block(gray, 0, 0, 320, 220)
    left, top, right, bottom = rect

    block_gx, block_gy = ShapeMatch._gradient_block(
        gray, left, top, right, bottom
    )

    assert np.array_equal(block_gx, full_gx[top:bottom, left:right])
    assert np.array_equal(block_gy, full_gy[top:bottom, left:right])


def test_gradient_block_handles_float_images():
    rng = np.random.default_rng(8)
    gray = rng.uniform(0.0, 255.0, (120, 140)).astype(np.float32)
    full_gx, full_gy = ShapeMatch._gradient_block(gray, 0, 0, 140, 120)

    block_gx, block_gy = ShapeMatch._gradient_block(gray, 20, 15, 111, 91)

    assert np.array_equal(block_gx, full_gx[15:91, 20:111])
    assert np.array_equal(block_gy, full_gy[15:91, 20:111])


def test_local_maps_use_the_same_gradients_as_the_full_pair():
    rng = np.random.default_rng(9)
    gray = rng.integers(0, 256, (300, 400), dtype=np.uint8)
    tool, _template = _trained()
    full_gx, full_gy = ShapeMatch._gradient_block(gray, 0, 0, 400, 300)
    x, y, scale = 173.4, 211.7, 0.97

    from_full = tool._geometry_local_maps(
        gray, full_gx, full_gy, x, y, scale, [None], [None], [None]
    )
    from_local = tool._geometry_local_maps(
        gray, None, None, x, y, scale, [None], [None], [None]
    )

    _lx, _ly, dt_full, offset_x, offset_y = from_full
    local_gx, local_gy, dt_local, local_x, local_y = from_local
    left, top = offset_x, offset_y
    bottom = top + local_gx.shape[0]
    right = left + local_gx.shape[1]

    assert (local_x, local_y) == (left, top)
    assert np.array_equal(local_gx, full_gx[top:bottom, left:right])
    assert np.array_equal(local_gy, full_gy[top:bottom, left:right])
    assert np.array_equal(dt_local, dt_full)


def test_refine_candidate_local_score_matches_the_full_pair():
    rng = np.random.default_rng(10)
    gray = rng.integers(0, 256, (360, 480), dtype=np.uint8)
    tool, _template = _trained()
    full_gx, full_gy = ShapeMatch._gradient_block(gray, 0, 0, 480, 360)
    candidate = {
        "x": 221.3,
        "y": 168.9,
        "angle": 4.2,
        "scale": 1.03,
        "peak": 1.0,
    }

    pose_local, _ = tool._refine_candidate(
        gray, None, None, [None], [None], [None], candidate,
        -30.0, 30.0, 0.9, 1.1,
    )
    pose_full, _ = tool._refine_candidate(
        gray, full_gx, full_gy, [None], [None], [None], candidate,
        -30.0, 30.0, 0.9, 1.1,
    )

    # The gradient values are identical; only the float32 rounding of the
    # local centre (x - left) can move the score in the last bits.  The final
    # poses are unaffected (1005-frame A/B gate: bit-identical results).
    assert pose_local[:4] == pose_full[:4]
    assert pose_local[4] == pytest.approx(pose_full[4], abs=1e-6)


def test_pre_gate_batch_matches_single_candidate_scores():
    rng = np.random.default_rng(11)
    tool, _template = _trained()
    search_gray = rng.integers(0, 256, (260, 340), dtype=np.uint8)
    gx, gy = ShapeMatch._gradient_block(search_gray, 0, 0, 340, 260)
    gx = gx.astype(np.float32)
    gy = gy.astype(np.float32)
    # A 4x downscaled search view with an origin offset.
    scale_x, scale_y = 0.25, 0.25
    origin_x, origin_y = 10.0, 20.0
    search_map = (scale_x, scale_y, origin_x, origin_y)
    model_scale = 1.0 / max(scale_x, scale_y)

    candidates = [
        {
            "x": float(rng.uniform(10, 320)),
            "y": float(rng.uniform(10, 240)),
            "angle": float(rng.uniform(-12.0, 12.0)),
            "scale": float(rng.uniform(0.92, 1.08)),
            "peak": 1.0,
        }
        for _ in range(17)
    ]
    batched = tool._candidate_geometry_batch(
        candidates, gx, gy, search_map, -30.0, 30.0, 0.9, 1.1
    )
    singles = [
        float(
            tool._dt_score(
                gx,
                gy,
                None,
                np.array([
                    float(candidate["x"]) * scale_x + origin_x
                ]),
                np.array([
                    float(candidate["y"]) * scale_y + origin_y
                ]),
                np.array([
                    float(np.clip(candidate["angle"], -30.0, 30.0))
                ]),
                np.array([
                    float(np.clip(candidate["scale"], 0.9, 1.1))
                ]),
                use_distance=False,
                model_scale=model_scale,
            )[0]
        )
        for candidate in candidates
    ]

    assert batched == singles


def test_pre_gate_batch_returns_none_without_gradients():
    tool, _template = _trained()
    candidate = {
        "x": 10.0,
        "y": 20.0,
        "angle": 0.0,
        "scale": 1.0,
        "peak": 1.0,
    }

    assert tool._candidate_geometry_batch(
        [candidate], None, None, (1.0, 1.0, 0.0, 0.0), 0.0, 0.0, 1.0, 1.0
    ) == [None]
