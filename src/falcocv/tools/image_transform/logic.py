"""Image Transform — geometric image warping with static/dynamic point pairs."""

import math

import cv2
import numpy as np

from falcocv.core.overlay_layer import OverlayType
from falcocv.core.pointcloud_utils import propagate_3d
from falcocv.core.port_types import IMAGE
from falcocv.core.tool_base import BaseTool
from falcocv.core.tool_inputs import image_input_error
from falcocv.core.tool_registry import register_tool
from falcocv.core.vision_image import VisionImage
from .overlay_warp import (
    transform_point,
    transform_points,
    warp_overlay_layers,
)

MODE_NAMES = ("Rotate", "Scale", "Translate", "Affine", "Perspective")
OUTPUT_SIZE_NAMES = ("Same as Input", "Auto Bounding Box", "Custom")
INTERPOLATIONS = {
    "Nearest": cv2.INTER_NEAREST,
    "Linear": cv2.INTER_LINEAR,
    "Cubic": cv2.INTER_CUBIC,
    "Lanczos": cv2.INTER_LANCZOS4,
}
BORDER_MODES = {
    "Constant": cv2.BORDER_CONSTANT,
    "Replicate": cv2.BORDER_REPLICATE,
    "Reflect": cv2.BORDER_REFLECT_101,
}

POINT_SOURCE_TYPES = frozenset({
    OverlayType.POINT,
    OverlayType.AXES,
    OverlayType.CIRCLE,
    OverlayType.ROI,
    OverlayType.LINE,
})

#: Static point references default to the fixture frame; the input fixture
#: maps them to image pixels once.  Dynamic references point to overlay
#: elements in the current input image and are already image-space.
DEFAULT_POINT_SPACE = "Fixture"


def _make_point_ref(
    *,
    mode="Static",
    x=0.0,
    y=0.0,
    space=DEFAULT_POINT_SPACE,
    source_tool="",
    ref_id="",
    type="POINT",
    match_index=0,
):
    return {
        "mode": mode,
        "x": float(x),
        "y": float(y),
        "space": space,
        "source_tool": source_tool,
        "ref_id": ref_id,
        "type": type,
        "match_index": int(match_index),
    }


def _make_pair(source, destination):
    return {"source": source, "dest": destination}


def default_affine_pairs():
    points = ((0.0, 0.0), (100.0, 0.0), (0.0, 100.0))
    return [
        _make_pair(
            _make_point_ref(x=x, y=y, space=DEFAULT_POINT_SPACE),
            _make_point_ref(x=x, y=y, space=DEFAULT_POINT_SPACE),
        )
        for x, y in points
    ]


def default_perspective_pairs():
    points = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))
    return [
        _make_pair(
            _make_point_ref(x=x, y=y, space=DEFAULT_POINT_SPACE),
            _make_point_ref(x=x, y=y, space=DEFAULT_POINT_SPACE),
        )
        for x, y in points
    ]


def _reference_point(elem):
    t = elem.element_type
    d = elem.data
    if t in (OverlayType.POINT, OverlayType.AXES, OverlayType.CIRCLE):
        c = d.get("center")
        if c is None or len(c) < 2:
            return None
        return float(c[0]), float(c[1])
    if t == OverlayType.ROI:
        roi = d.get("roi")
        if not roi or len(roi) < 4:
            return None
        return (
            float(roi[0]) + float(roi[2]) / 2.0,
            float(roi[1]) + float(roi[3]) / 2.0,
        )
    if t == OverlayType.LINE:
        s = d.get("start")
        e = d.get("end")
        if s is None or e is None:
            return None
        return (
            (float(s[0]) + float(e[0])) / 2.0,
            (float(s[1]) + float(e[1])) / 2.0,
        )
    return None


def enumerate_point_sources(v_img):
    """List point-like overlay sources available on ``v_img``."""
    if not isinstance(v_img, VisionImage):
        return []
    items = []
    seen = {}
    for layer_name, layer in v_img.overlay_layers.items():
        for idx, elem in enumerate(layer.elements):
            if elem.element_type not in POINT_SOURCE_TYPES:
                continue
            pt = _reference_point(elem)
            if pt is None:
                continue
            source_tool = elem.source_tool or ""
            ref_id = elem.ref_id or ""
            type_name = elem.element_type.name
            triple = (source_tool, ref_id, type_name)
            occurrence = seen.get(triple, 0)
            seen[triple] = occurrence + 1
            base = source_tool or "?"
            if ref_id:
                label = f"{base} / {ref_id} ({type_name})"
            else:
                label = f"{base} #{idx} ({type_name})"
            if occurrence > 0:
                label += f" [#{occurrence + 1}]"
            items.append({
                "source_tool": source_tool,
                "ref_id": ref_id,
                "type": type_name,
                "match_index": occurrence,
                "label": label,
                "point": pt,
                "layer": layer_name,
                "elem_idx": idx,
            })
    return items


def resolve_point_ref(v_img, ref, label):
    """Resolve a static/dynamic point reference to input image pixels."""
    if not isinstance(ref, dict):
        raise ValueError(f"{label} is not configured")
    mode = str(ref.get("mode", "Static")).strip().lower()
    if mode == "static":
        try:
            x = float(ref.get("x", 0.0))
            y = float(ref.get("y", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: invalid static coordinates") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{label}: static coordinates must be finite")
        space = str(ref.get("space", DEFAULT_POINT_SPACE)).strip().lower()
        if space in ("image", "image pixels", "pixels"):
            return x, y
        if space.startswith("fixture"):
            # Framework fixture mapping: fixture-relative -> image pixels.
            img_x, img_y, _, _, _ = v_img.fixture_to_image(
                [x, y, 0.0, 0.0, 0.0]
            )
            return float(img_x), float(img_y)
        raise ValueError(f"{label}: unknown coordinate space {ref.get('space')!r}")
    if mode == "dynamic":
        source_tool = str(ref.get("source_tool", "") or "")
        ref_id = str(ref.get("ref_id", "") or "")
        type_name = str(ref.get("type", "POINT") or "POINT").upper()
        try:
            match_index = int(ref.get("match_index", 0) or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: invalid dynamic point index") from exc
        items = enumerate_point_sources(v_img)
        matches = [
            item for item in items
            if item["source_tool"] == source_tool
            and item["ref_id"] == ref_id
            and item["type"] == type_name
        ]
        if not matches or match_index < 0 or match_index >= len(matches):
            display = source_tool or "?"
            if ref_id:
                display += f".{ref_id}"
            display += f" ({type_name})"
            raise ValueError(
                f"{label}: dynamic point source not found: {display}"
            )
        return matches[match_index]["point"]
    raise ValueError(f"{label}: unknown point mode {ref.get('mode')!r}")


def _normalize_mode(value):
    text = str(value or "Rotate").strip().lower()
    for name in MODE_NAMES:
        if name.lower() == text:
            return name
    raise ValueError(f"Unknown transform mode: {value!r}")


def _normalize_output_size(value):
    text = str(value or "Same as Input").strip().lower().replace("_", " ")
    aliases = {
        "same": "Same as Input",
        "same as input": "Same as Input",
        "auto": "Auto Bounding Box",
        "auto bounding box": "Auto Bounding Box",
        "auto bbox": "Auto Bounding Box",
        "custom": "Custom",
        "custom width/height": "Custom",
    }
    if text in aliases:
        return aliases[text]
    raise ValueError(f"Unknown output size mode: {value!r}")


def _normalize_interpolation(value):
    text = str(value or "Linear").strip().lower()
    mapping = {k.lower(): v for k, v in INTERPOLATIONS.items()}
    mapping.update({
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
    })
    if text not in mapping:
        raise ValueError(f"Unknown interpolation: {value!r}")
    return mapping[text]


def _normalize_border(value):
    text = str(value or "Constant").strip().lower()
    mapping = {k.lower(): v for k, v in BORDER_MODES.items()}
    if text not in mapping:
        raise ValueError(f"Unknown border mode: {value!r}")
    return mapping[text]


def _as_float(params, key, default=0.0):
    try:
        value = float(params.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {key!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Numeric value for {key!r} must be finite")
    return value


def _as_int(params, key, default=0):
    try:
        value = int(round(float(params.get(key, default))))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer value for {key!r}") from exc
    return value


def _rotation_matrix(angle_deg, cx, cy):
    """Framework angle convention: positive = clockwise on screen."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [
            [c, -s, cx - c * cx + s * cy],
            [s, c, cy - s * cx - c * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _scale_matrix(sx, sy, ax, ay):
    return np.array(
        [
            [sx, 0.0, ax - sx * ax],
            [0.0, sy, ay - sy * ay],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _translation_matrix(dx, dy):
    return np.array(
        [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _resolve_anchor(v_img, params, prefix):
    mode = str(params.get(f"{prefix}_mode", "Image Center"))
    if mode.strip().lower().startswith("custom"):
        return (
            _as_float(params, f"{prefix}_x", 0.0),
            _as_float(params, f"{prefix}_y", 0.0),
        )
    h, w = v_img.data.shape[:2]
    return (w - 1) / 2.0, (h - 1) / 2.0


def _points_degenerate(points):
    pts = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return True
    span_x = float(np.ptp(pts[:, 0])) if len(pts) else 0.0
    span_y = float(np.ptp(pts[:, 1])) if len(pts) else 0.0
    scale = max(1.0, span_x, span_y)
    tol = 1e-9 * scale * scale
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            for k in range(j + 1, len(pts)):
                ax = pts[j, 0] - pts[i, 0]
                ay = pts[j, 1] - pts[i, 1]
                bx = pts[k, 0] - pts[i, 0]
                by = pts[k, 1] - pts[i, 1]
                if abs(ax * by - ay * bx) <= tol:
                    return True
    return False


def _resolve_pairs(v_img, params, key, count, mode_label):
    pairs = params.get(key)
    if not isinstance(pairs, list) or len(pairs) < count:
        raise ValueError(f"{mode_label} needs {count} point pairs")
    sources = []
    destinations = []
    for index in range(count):
        pair = pairs[index]
        if not isinstance(pair, dict):
            raise ValueError(f"{mode_label} point pair {index + 1} is invalid")
        source = resolve_point_ref(
            v_img, pair.get("source"), f"Point {index + 1} source"
        )
        destination = resolve_point_ref(
            v_img, pair.get("dest"), f"Point {index + 1} destination"
        )
        sources.append(source)
        destinations.append(destination)
    src = np.asarray(sources, dtype=np.float64)
    dst = np.asarray(destinations, dtype=np.float64)
    if _points_degenerate(src):
        raise ValueError(
            f"{mode_label} source points are degenerate "
            "(duplicate or collinear)"
        )
    if _points_degenerate(dst):
        raise ValueError(
            f"{mode_label} destination points are degenerate "
            "(duplicate or collinear)"
        )
    return src, dst


def _affine_from_pairs(v_img, params):
    src, dst = _resolve_pairs(v_img, params, "affine_pairs", 3, "Affine")
    try:
        m = cv2.getAffineTransform(
            src.astype(np.float32), dst.astype(np.float32)
        ).astype(np.float64)
    except cv2.error as exc:
        raise ValueError("Affine points produced an invalid transform") from exc
    if not np.all(np.isfinite(m)):
        raise ValueError("Affine points produced a non-finite transform")
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = m
    return H


def _perspective_from_pairs(v_img, params):
    src, dst = _resolve_pairs(v_img, params, "perspective_pairs", 4, "Perspective")
    try:
        H = cv2.getPerspectiveTransform(
            src.astype(np.float32), dst.astype(np.float32)
        ).astype(np.float64)
    except cv2.error as exc:
        raise ValueError("Perspective points produced an invalid transform") from exc
    if not np.all(np.isfinite(H)):
        raise ValueError("Perspective points produced a non-finite transform")
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("Perspective points produced a singular transform")
    return H


def _input_pixel_bounds(h, w):
    return np.array(
        [
            [-0.5, -0.5],
            [w - 0.5, -0.5],
            [w - 0.5, h - 0.5],
            [-0.5, h - 0.5],
        ],
        dtype=np.float64,
    )


def _validate_perspective_image_plane(H, h, w):
    corners = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]],
        dtype=np.float64,
    )
    denom = H[2, 0] * corners[:, 0] + H[2, 1] * corners[:, 1] + H[2, 2]
    if np.any(np.abs(denom) < 1e-9) or not np.all(np.isfinite(denom)):
        raise ValueError(
            "Perspective transform is degenerate across the image plane"
        )
    if not (np.all(denom > 0) or np.all(denom < 0)):
        raise ValueError(
            "Perspective transform crosses the horizon inside the image"
        )
    mapped = transform_points(H, corners)
    if mapped is None:
        raise ValueError("Perspective transform maps image corners to infinity")


def compute_transform(v_img, params):
    """Build the forward pixel transform ``(H, (out_h, out_w), is_perspective)``."""
    h, w = v_img.data.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Input image is empty")
    mode = _normalize_mode(params.get("mode", "Rotate"))
    is_perspective = mode == "Perspective"

    if mode == "Rotate":
        angle = _as_float(params, "angle", 0.0)
        cx, cy = _resolve_anchor(v_img, params, "center")
        H_raw = _rotation_matrix(angle, cx, cy)
    elif mode == "Scale":
        sx = _as_float(params, "scale_x", 1.0)
        sy = _as_float(params, "scale_y", 1.0)
        if abs(sx) < 1e-9 or abs(sy) < 1e-9:
            raise ValueError("Scale factors must be non-zero")
        ax, ay = _resolve_anchor(v_img, params, "anchor")
        H_raw = _scale_matrix(sx, sy, ax, ay)
    elif mode == "Translate":
        dx = _as_float(params, "dx", 0.0)
        dy = _as_float(params, "dy", 0.0)
        H_raw = _translation_matrix(dx, dy)
    elif mode == "Affine":
        H_raw = _affine_from_pairs(v_img, params)
    else:
        H_raw = _perspective_from_pairs(v_img, params)

    output_size = _normalize_output_size(params.get("output_size", "Same as Input"))
    if mode in ("Translate", "Affine", "Perspective") and output_size == "Auto Bounding Box":
        raise ValueError(
            f"Auto Bounding Box is not supported for {mode}; "
            "use Same as Input or Custom"
        )

    out_w, out_h = w, h
    H = H_raw
    if output_size in ("Auto Bounding Box", "Custom") and mode in ("Rotate", "Scale"):
        mapped = transform_points(H_raw, _input_pixel_bounds(h, w))
        if mapped is None:
            raise ValueError("Transform maps image bounds to infinity")
        min_x = float(mapped[:, 0].min())
        max_x = float(mapped[:, 0].max())
        min_y = float(mapped[:, 1].min())
        max_y = float(mapped[:, 1].max())
        if output_size == "Auto Bounding Box":
            span_x = max_x - min_x
            span_y = max_y - min_y
            out_w = max(1, int(math.ceil(span_x - 1e-7)))
            out_h = max(1, int(math.ceil(span_y - 1e-7)))
        else:
            out_w = _as_int(params, "output_width", 0)
            out_h = _as_int(params, "output_height", 0)
            if out_w <= 0 or out_h <= 0:
                raise ValueError("Output width and height must be positive")
        shift_x = (out_w - 1) / 2.0 - (min_x + max_x) / 2.0
        shift_y = (out_h - 1) / 2.0 - (min_y + max_y) / 2.0
        H = _translation_matrix(shift_x, shift_y) @ H_raw
    elif output_size == "Custom":
        out_w = _as_int(params, "output_width", 0)
        out_h = _as_int(params, "output_height", 0)
        if out_w <= 0 or out_h <= 0:
            raise ValueError("Output width and height must be positive")
        H = H_raw
    else:
        H = H_raw
        out_w, out_h = w, h

    if not np.all(np.isfinite(H)):
        raise ValueError("Transform matrix is not finite")
    if is_perspective or (
        abs(H[2, 0]) > 1e-12 or abs(H[2, 1]) > 1e-12 or abs(H[2, 2] - 1.0) > 1e-12
    ):
        _validate_perspective_image_plane(H, h, w)
        is_perspective = True
    return H, (out_h, out_w), is_perspective


def transform_fixture(H, x, y, angle):
    """Transform the input fixture pose with the forward pixel matrix."""
    origin = transform_point(H, float(x), float(y))
    if origin is None:
        raise ValueError("Input fixture maps to infinity")
    rad = math.radians(float(angle))
    dx, dy = math.cos(rad), math.sin(rad)
    tip = transform_point(H, float(x) + dx, float(y) + dy)
    if tip is None:
        raise ValueError("Input fixture orientation maps to infinity")
    new_angle = math.degrees(math.atan2(tip[1] - origin[1], tip[0] - origin[0]))
    return origin[0], origin[1], new_angle


def _border_value(data, value):
    if data.ndim == 2:
        return float(value)
    channels = data.shape[2]
    if channels <= 1:
        return float(value)
    return tuple(float(value) for _ in range(channels))


def _warp_image(data, H, out_shape, is_perspective, params):
    interp = _normalize_interpolation(params.get("interpolation", "Linear"))
    border = _normalize_border(params.get("border_mode", "Constant"))
    value = _as_float(params, "border_value", 0.0)
    out_h, out_w = out_shape
    dsize = (out_w, out_h)
    border_value = _border_value(data, value)
    if is_perspective:
        return cv2.warpPerspective(
            data,
            H,
            dsize,
            flags=interp,
            borderMode=border,
            borderValue=border_value,
        )
    return cv2.warpAffine(
        data,
        H[:2],
        dsize,
        flags=interp,
        borderMode=border,
        borderValue=border_value,
    )


@register_tool(prefix="[XFRM]", default_name="Image Transform", group="Processing")
class ImageTransform(BaseTool):
    input_port_types = {"input image": IMAGE}
    output_port_types = {"output image": IMAGE}

    def __init__(self, name="Image Transform"):
        super().__init__(name)
        self.inputs = {"input image": None}
        self.outputs = {"output image": None}
        self.params = {
            "mode": "Rotate",
            "angle": 0.0,
            "center_mode": "Image Center",
            "center_x": 0.0,
            "center_y": 0.0,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "anchor_mode": "Image Center",
            "anchor_x": 0.0,
            "anchor_y": 0.0,
            "dx": 0.0,
            "dy": 0.0,
            "affine_pairs": default_affine_pairs(),
            "perspective_pairs": default_perspective_pairs(),
            "output_size": "Same as Input",
            "output_width": 640,
            "output_height": 480,
            "interpolation": "Linear",
            "border_mode": "Constant",
            "border_value": 0.0,
        }

    def run(self, advance=False):
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - surface the failure in the tool
            self.outputs["output image"] = None
            if isinstance(exc, ValueError) and str(exc).startswith("Input image"):
                self.set_error(str(exc))
            elif isinstance(exc, ValueError):
                self.set_error(f"Image transform failed: {exc}")
            else:
                self.set_error(
                    f"Image transform failed: {type(exc).__name__}: {exc}"
                )
        finally:
            self.data_changed.emit()

    def _run(self):
        self.outputs["output image"] = None
        img_input = self.inputs.get("input image")
        problem = image_input_error(img_input)
        if problem:
            self.set_error(problem)
            return
        img = (
            img_input
            if isinstance(img_input, VisionImage)
            else VisionImage.from_array(img_input)
        )
        H, out_shape, is_perspective = compute_transform(img, self.params)

        in_h, in_w = img.data.shape[:2]
        out_h, out_w = out_shape
        is_identity = (
            out_h == in_h
            and out_w == in_w
            and np.allclose(H, np.eye(3), atol=1e-9, rtol=0.0)
        )
        if is_identity:
            self.outputs["output image"] = img
            return

        transformed = _warp_image(
            img.data, H, out_shape, is_perspective, self.params
        )
        out = VisionImage(
            transformed,
            x=img.x,
            y=img.y,
            angle=img.angle,
            scale_x=img.scale_x,
            scale_y=img.scale_y,
            scale_z=img.scale_z,
            offset_z=img.offset_z,
        )
        new_x, new_y, new_angle = transform_fixture(
            H, img.x, img.y, img.angle
        )
        out.apply_fixture(
            new_x,
            new_y,
            new_angle,
            use_x=True,
            use_y=True,
            use_angle=True,
        )
        warp_overlay_layers(
            img, out, H, out_shape, is_perspective=is_perspective
        )
        propagate_3d(img, out, regenerate=True)
        self.outputs["output image"] = out

    def get_config_widget(self):
        from .config import ImageTransformConfig

        return ImageTransformConfig(self)
