"""Vectorized RANSAC selection must match the historical scalar loop."""

import math

import numpy as np
import pytest

from falcocv.core import fitting


def _reference_least_median(
    points, model_fn, residuals_fn, sample_size, iterations, min_keep, seed
):
    rng = np.random.default_rng(seed)
    best_model, best_key = None, None
    core_size = max(min_keep, len(points) // 2)
    for _ in range(max(1, int(iterations))):
        sample = rng.choice(len(points), size=sample_size, replace=False)
        candidate = model_fn(points[sample])
        if candidate is None:
            continue
        residuals = residuals_fn(points, *candidate)
        ordered = np.sort(residuals)
        core = ordered[:core_size]
        count = len(ordered)
        if count % 2:
            median = float(ordered[count // 2])
        else:
            middle = count // 2
            median = float((ordered[middle - 1] + ordered[middle]) / 2.0)
        key = (median, float(np.mean(core**2)))
        if best_key is None or key < best_key:
            best_key, best_model = key, candidate
    return best_model


def _reference_fit_line(
    points,
    *,
    robust=True,
    threshold=0.0,
    iterations=200,
    max_outlier_fraction=0.0,
    seed=0,
):
    pts = fitting.clean_points(points)
    if len(pts) < 2:
        raise ValueError(f"line fit needs at least 2 valid points (found {len(pts)})")
    model = fitting._line_model(pts)
    if model is None:
        return None
    if robust and len(pts) >= 3:
        selected = _reference_least_median(
            pts, fitting._line_model, fitting._line_residuals,
            2, iterations, 2, seed,
        )
        if selected is not None:
            model = selected
        model, inliers, cap_exceeded = fitting._trim_model(
            pts, model, fitting._line_model, fitting._line_residuals,
            threshold=float(threshold),
            fraction=min(max(float(max_outlier_fraction), 0.0), 0.5),
            min_keep=2,
        )
    else:
        inliers = np.ones(len(pts), dtype=bool)
        cap_exceeded = False
    residuals = fitting._line_residuals(pts, *model)
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    point, direction = model
    return fitting.LineFit(
        point=point,
        direction=direction,
        angle_deg=math.degrees(math.atan2(-direction[1], direction[0])),
        rms=rms,
        inliers=inliers,
        count=int(inliers.sum()),
        cap_exceeded=cap_exceeded,
    )


def _reference_fit_circle(
    points,
    *,
    robust=True,
    threshold=0.0,
    iterations=200,
    max_outlier_fraction=0.0,
    seed=0,
):
    pts = fitting.clean_points(points)
    if len(pts) < 3:
        raise ValueError(
            f"circle fit needs at least 3 valid points (found {len(pts)})"
        )
    model = fitting._circle_model(pts)
    if model is None:
        return None
    if robust and len(pts) >= 4:
        selected = _reference_least_median(
            pts, fitting._circle_model, fitting._circle_residuals,
            3, iterations, 3, seed,
        )
        if selected is not None:
            model = selected
        model, inliers, cap_exceeded = fitting._trim_model(
            pts, model, fitting._circle_model, fitting._circle_residuals,
            threshold=float(threshold),
            fraction=min(max(float(max_outlier_fraction), 0.0), 0.5),
            min_keep=3,
        )
    else:
        inliers = np.ones(len(pts), dtype=bool)
        cap_exceeded = False
    residuals = fitting._circle_residuals(pts, *model)
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    center, radius = model
    return fitting.CircleFit(
        center=center,
        radius=float(radius),
        rms=rms,
        inliers=inliers,
        count=int(inliers.sum()),
        cap_exceeded=cap_exceeded,
    )


def _assert_same_line(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert np.array_equal(actual.inliers, expected.inliers)
    assert np.array_equal(actual.point, expected.point)
    assert np.array_equal(actual.direction, expected.direction)
    assert actual.angle_deg == expected.angle_deg
    assert actual.rms == expected.rms
    assert actual.count == expected.count
    assert actual.cap_exceeded == expected.cap_exceeded


def _assert_same_circle(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert np.array_equal(actual.inliers, expected.inliers)
    assert np.array_equal(actual.center, expected.center)
    assert actual.radius == expected.radius
    assert actual.rms == expected.rms
    assert actual.count == expected.count
    assert actual.cap_exceeded == expected.cap_exceeded


@pytest.mark.parametrize("seed", range(25))
def test_line_ransac_matches_scalar_reference(seed):
    rng = np.random.default_rng(seed + 2000)
    n = int(rng.integers(4, 35))
    t = rng.uniform(-100, 100, n)
    points = np.column_stack(
        [t + 100, 0.3 * t + 40 + rng.normal(0, 0.2, n)]
    )
    if n > 5:
        count = max(1, n // 5)
        points[rng.integers(0, n, count)] += rng.normal(0, 15, (count, 2))

    expected = _reference_fit_line(
        points, seed=seed, max_outlier_fraction=0.2
    )
    actual = fitting.fit_line(
        points, seed=seed, max_outlier_fraction=0.2
    )
    _assert_same_line(actual, expected)


@pytest.mark.parametrize("seed", range(25))
def test_circle_ransac_matches_scalar_reference(seed):
    rng = np.random.default_rng(seed + 3000)
    n = int(rng.integers(5, 35))
    theta = rng.uniform(0, 2 * np.pi, n)
    radius = 60 + rng.normal(0, 0.2, n)
    points = np.column_stack(
        [
            150 + radius * np.cos(theta),
            150 + radius * np.sin(theta),
        ]
    )
    if n > 7:
        count = max(1, n // 6)
        points[rng.integers(0, n, count)] += rng.normal(0, 8, (count, 2))

    expected = _reference_fit_circle(
        points, seed=seed, max_outlier_fraction=0.2
    )
    actual = fitting.fit_circle(
        points, seed=seed, max_outlier_fraction=0.2
    )
    _assert_same_circle(actual, expected)


def test_fitting_degenerate_cases_match_scalar_reference():
    line_cases = [
        np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
        np.array([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]]),
        np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0], [30.0, 31.0]]),
    ]
    for points in line_cases:
        for threshold in (0.0, 2.5):
            expected = _reference_fit_line(
                points, threshold=threshold, seed=7
            )
            actual = fitting.fit_line(points, threshold=threshold, seed=7)
            _assert_same_line(actual, expected)

    circle_cases = [
        np.array(
            [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]
        ),
        np.array(
            [[5.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]]
        ),
        np.column_stack(
            [
                100 + 25 * np.cos(np.linspace(0, 2 * np.pi, 9, endpoint=False)),
                100 + 25 * np.sin(np.linspace(0, 2 * np.pi, 9, endpoint=False)),
            ]
        ),
    ]
    for points in circle_cases:
        for threshold in (0.0, 2.5):
            expected = _reference_fit_circle(
                points, threshold=threshold, seed=7
            )
            actual = fitting.fit_circle(points, threshold=threshold, seed=7)
            _assert_same_circle(actual, expected)
