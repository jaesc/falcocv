"""Overlay warping helpers for Image Transform.

All 2D overlay primitives are transformed with the same forward pixel matrix
as the image (``H`` maps input image pixels to output image pixels).  When an
ROI or circle can no longer be represented as the original primitive under a
general affine/perspective warp it is converted to a polygon.
"""

import math

import cv2
import numpy as np

from falcocv.core.overlay_layer import OverlayElement, OverlayType


def transform_point(H, x, y):
    """Map one point through 3x3 homogeneous ``H``; None if non-finite."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(w) < 1e-12 or not math.isfinite(w):
        return None
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return float(u), float(v)


def transform_points(H, points):
    """Map an ``(N, 2)`` point array through ``H``; None if any is invalid."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.size == 0:
        return arr.copy()
    xs = arr[:, 0]
    ys = arr[:, 1]
    denom = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
    if np.any(np.abs(denom) < 1e-12) or not np.all(np.isfinite(denom)):
        return None
    u = (H[0, 0] * xs + H[0, 1] * ys + H[0, 2]) / denom
    v = (H[1, 0] * xs + H[1, 1] * ys + H[1, 2]) / denom
    out = np.column_stack([u, v])
    if not np.all(np.isfinite(out)):
        return None
    return out


def _local_jacobian(H, x, y):
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(w) < 1e-12:
        return None
    num_x = H[0, 0] * x + H[0, 1] * y + H[0, 2]
    num_y = H[1, 0] * x + H[1, 1] * y + H[1, 2]
    w2 = w * w
    return np.array(
        [
            [
                (H[0, 0] * w - num_x * H[2, 0]) / w2,
                (H[0, 1] * w - num_x * H[2, 1]) / w2,
            ],
            [
                (H[1, 0] * w - num_y * H[2, 0]) / w2,
                (H[1, 1] * w - num_y * H[2, 1]) / w2,
            ],
        ],
        dtype=np.float64,
    )


def _similarity_scale(H):
    """Return ``(scale)`` when H's linear part is a proper similarity."""
    if not np.allclose(H[2], (0.0, 0.0, 1.0), atol=1e-9):
        return None
    A = np.asarray(H[:2, :2], dtype=np.float64)
    col0 = A[:, 0]
    col1 = A[:, 1]
    n0 = float(np.linalg.norm(col0))
    n1 = float(np.linalg.norm(col1))
    if n0 <= 1e-12 or n1 <= 1e-12:
        return None
    if abs(n0 - n1) > 1e-6 * max(n0, n1):
        return None
    if abs(float(np.dot(col0, col1))) > 1e-6 * n0 * n1:
        return None
    if float(np.linalg.det(A)) <= 0:
        return None
    return n0


def _new_element(elem, element_type, data):
    return OverlayElement(
        element_type=element_type,
        data=data,
        visible=elem.visible,
        priority=elem.priority,
        style=elem.style.copy(),
        source_tool=elem.source_tool,
        ref_id=elem.ref_id,
    )


def _transform_contour(H, data):
    raw = data.get("contour", [])
    if not raw:
        return dict(data)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return dict(data)
    if arr.size == 0 or arr.shape[-1] != 2:
        return dict(data)
    mapped = transform_points(H, arr.reshape(-1, 2))
    if mapped is None:
        return None
    new_data = dict(data)
    new_data["contour"] = mapped.reshape(arr.shape).tolist()
    return new_data


def _transform_roi(elem, H):
    data = elem.data
    roi = list(data.get("roi", [0.0, 0.0, 0.0, 0.0, 0.0]))
    while len(roi) < 5:
        roi.append(0.0)
    x, y, w, h = (float(v) for v in roi[:4])
    angle = float(roi[4])
    cx, cy = x + w / 2.0, y + h / 2.0
    scale = _similarity_scale(H)
    if scale is not None:
        new_center = transform_point(H, cx, cy)
        if new_center is None:
            return None
        rad = math.radians(angle)
        dx, dy = math.cos(rad), math.sin(rad)
        vec = H[:2, :2] @ np.array([dx, dy], dtype=np.float64)
        new_angle = math.degrees(math.atan2(float(vec[1]), float(vec[0])))
        new_w, new_h = w * scale, h * scale
        new_data = dict(data)
        new_data["roi"] = [
            new_center[0] - new_w / 2.0,
            new_center[1] - new_h / 2.0,
            new_w,
            new_h,
            new_angle,
        ]
        # Existing fill_image cannot follow a changed scale/rotation.
        new_data.pop("fill_image", None)
        return _new_element(elem, OverlayType.ROI, new_data)

    rad = math.radians(angle)
    ux = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    uy = np.array([-math.sin(rad), math.cos(rad)], dtype=np.float64)
    center = np.array([cx, cy], dtype=np.float64)
    corners = np.array(
        [
            center - ux * (w / 2.0) - uy * (h / 2.0),
            center + ux * (w / 2.0) - uy * (h / 2.0),
            center + ux * (w / 2.0) + uy * (h / 2.0),
            center - ux * (w / 2.0) + uy * (h / 2.0),
        ],
        dtype=np.float64,
    )
    mapped = transform_points(H, corners)
    if mapped is None:
        return None
    new_data = {
        "points": mapped.tolist(),
        "color": tuple(data.get("color", (255, 128, 0))),
        "thickness": data.get("thickness", 2),
        "fill": bool(data.get("fill", False)),
        "fill_alpha": float(data.get("fill_alpha", 0.5)),
    }
    return _new_element(elem, OverlayType.POLYGON, new_data)


def _transform_circle(elem, H):
    data = elem.data
    center = tuple(float(v) for v in data.get("center", (0.0, 0.0)))
    radius = max(0.0, float(data.get("radius", 0.0)))
    scale = _similarity_scale(H)
    if scale is not None:
        new_center = transform_point(H, center[0], center[1])
        if new_center is None:
            return None
        new_data = dict(data)
        new_data["center"] = new_center
        new_data["radius"] = radius * scale
        return _new_element(elem, OverlayType.CIRCLE, new_data)

    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    ring = np.column_stack(
        [
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        ]
    )
    mapped = transform_points(H, ring)
    if mapped is None:
        return None
    new_data = {
        "points": mapped.tolist(),
        "color": tuple(data.get("color", (0, 255, 0))),
        "thickness": data.get("thickness", 2),
        "fill": bool(data.get("fill", False)),
        "fill_alpha": float(data.get("fill_alpha", 0.5)),
    }
    return _new_element(elem, OverlayType.POLYGON, new_data)


def _transform_axes(elem, H):
    data = elem.data
    center = tuple(float(v) for v in data.get("center", (0.0, 0.0)))
    angle = float(data.get("angle", 0.0))
    length = float(data.get("length", 30.0))
    new_center = transform_point(H, center[0], center[1])
    if new_center is None:
        return None
    rad = math.radians(angle)
    unit_x, unit_y = math.cos(rad), math.sin(rad)
    new_tip = transform_point(
        H, center[0] + unit_x, center[1] + unit_y
    )
    if new_tip is None:
        return None
    vx = new_tip[0] - new_center[0]
    vy = new_tip[1] - new_center[1]
    new_angle = math.degrees(math.atan2(vy, vx))
    new_length = length * math.hypot(vx, vy)
    new_data = dict(data)
    new_data["center"] = new_center
    new_data["angle"] = new_angle
    new_data["length"] = new_length
    return _new_element(elem, OverlayType.AXES, new_data)


def _warp_mask(elem, H, out_shape, is_perspective):
    data = elem.data
    mask = data.get("mask")
    if not isinstance(mask, np.ndarray) or mask.size == 0:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        return None
    if mask.dtype == np.bool_:
        mask = mask.astype(np.uint8) * 255
    elif mask.dtype != np.uint8:
        if mask.dtype.kind == "f" and float(mask.max()) <= 1.0:
            mask = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
        else:
            mask = np.clip(mask, 0, 255).astype(np.uint8)
    origin = data.get("origin", (0.0, 0.0))
    ox, oy = float(origin[0]), float(origin[1])
    translate = np.array(
        [[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_local = H @ translate
    mh, mw = mask.shape[:2]
    corners = np.array(
        [
            [-0.5, -0.5],
            [mw - 0.5, -0.5],
            [mw - 0.5, mh - 0.5],
            [-0.5, mh - 0.5],
        ],
        dtype=np.float64,
    )
    mapped = transform_points(H_local, corners)
    if mapped is None:
        return None
    h_out, w_out = out_shape
    x0 = max(0, int(math.floor(float(mapped[:, 0].min()))))
    y0 = max(0, int(math.floor(float(mapped[:, 1].min()))))
    x1 = min(w_out, int(math.ceil(float(mapped[:, 0].max()))) + 1)
    y1 = min(h_out, int(math.ceil(float(mapped[:, 1].max()))) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    M = H_local.copy()
    M[0, 2] -= x0
    M[1, 2] -= y0
    perspective = is_perspective or (
        abs(M[2, 0]) > 1e-12 or abs(M[2, 1]) > 1e-12
    )
    if perspective:
        warped = cv2.warpPerspective(
            mask,
            M,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        warped = cv2.warpAffine(
            mask,
            M[:2],
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    rows = np.flatnonzero(np.any(warped, axis=1))
    cols = np.flatnonzero(np.any(warped, axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    cy0, cy1 = int(rows[0]), int(rows[-1])
    cx0, cx1 = int(cols[0]), int(cols[-1])
    crop = np.ascontiguousarray(warped[cy0:cy1 + 1, cx0:cx1 + 1])
    new_data = dict(data)
    new_data["mask"] = crop
    new_data["origin"] = (
        float(x0 + cx0),
        float(y0 + cy0),
    )
    return _new_element(elem, OverlayType.MASK, new_data)


def transform_overlay_element(elem, H, out_shape, is_perspective=False):
    """Return a transformed copy of ``elem`` (or None if it maps nowhere)."""
    if not isinstance(H, np.ndarray):
        H = np.asarray(H, dtype=np.float64)
    H = H.astype(np.float64, copy=False)
    t = elem.element_type
    data = elem.data

    if t == OverlayType.MASK:
        return _warp_mask(elem, H, out_shape, is_perspective)

    if t == OverlayType.POINT:
        center = transform_point(H, float(data["center"][0]), float(data["center"][1]))
        if center is None:
            return None
        new_data = dict(data)
        new_data["center"] = center
        return _new_element(elem, t, new_data)

    if t == OverlayType.LINE:
        start = transform_point(H, float(data["start"][0]), float(data["start"][1]))
        end = transform_point(H, float(data["end"][0]), float(data["end"][1]))
        if start is None or end is None:
            return None
        new_data = dict(data)
        new_data["start"] = start
        new_data["end"] = end
        return _new_element(elem, t, new_data)

    if t == OverlayType.CIRCLE:
        return _transform_circle(elem, H)

    if t == OverlayType.ROI:
        return _transform_roi(elem, H)

    if t == OverlayType.AXES:
        return _transform_axes(elem, H)

    if t == OverlayType.TEXT:
        pos = transform_point(
            H, float(data["position"][0]), float(data["position"][1])
        )
        if pos is None:
            return None
        new_data = dict(data)
        new_data["position"] = pos
        return _new_element(elem, t, new_data)

    if t == OverlayType.CONTOUR:
        new_data = _transform_contour(H, data)
        if new_data is None:
            return None
        return _new_element(elem, t, new_data)

    if t == OverlayType.POLYGON:
        raw = data.get("points", [])
        if not raw:
            return _new_element(elem, t, dict(data))
        mapped = transform_points(H, raw)
        if mapped is None:
            return None
        new_data = dict(data)
        new_data["points"] = mapped.tolist()
        return _new_element(elem, t, new_data)

    # Unknown / 3D world overlays: keep them as-is (not rendered in 2D).
    return elem.copy()


def warp_overlay_layers(src_img, out_img, H, out_shape, is_perspective=False):
    """Copy every overlay layer of ``src_img`` onto ``out_img``, transformed."""
    for layer_name, layer in src_img.overlay_layers.items():
        new_layer = out_img.get_overlay_layer(
            layer_name, source_tool=layer.source_tool
        )
        new_layer.visible = layer.visible
        new_layer.z_order = layer.z_order
        new_layer.elements = []
        for elem in layer.elements:
            transformed = transform_overlay_element(
                elem, H, out_shape, is_perspective=is_perspective
            )
            if transformed is not None:
                new_layer.elements.append(transformed)
