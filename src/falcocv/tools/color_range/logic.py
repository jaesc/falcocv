"""Color Range — HSV color segmentation with ROI and morphology."""

import math

import cv2
import numpy as np

from falcocv.core.port_types import IMAGE, RESULTS
from falcocv.core.pointcloud_utils import propagate_3d
from falcocv.core.roi_utils import (
    composite_mask_to_full,
    create_roi_only_output,
    extract_roi,
)
from falcocv.core.tool_base import BaseTool, ToolResult, ToolResults
from falcocv.core.tool_inputs import image_input_error
from falcocv.core.tool_registry import register_tool
from falcocv.core.vision_image import VisionImage

#: Color-picker tolerances: hue in OpenCV units (0-179), S/V in 0-255.
PICK_HUE_TOLERANCE = 10
PICK_SV_TOLERANCE = 60

#: Translucent mask overlay defaults (colors are BGR tuples).
DEFAULT_MASK_OVERLAY_ALPHA = 0.35
DEFAULT_MASK_OVERLAY_COLOR = (255, 255, 0)

_MORPH_SHAPES = {
    "Ellipse": cv2.MORPH_ELLIPSE,
    "Rectangle": cv2.MORPH_RECT,
    "Cross": cv2.MORPH_CROSS,
}


class ColorRangeResult(ToolResult):
    """Summary of the matched pixels inside the processed ROI."""

    def __init__(
        self,
        pixels,
        coverage,
        centroid_x,
        centroid_y,
        bbox_x,
        bbox_y,
        bbox_width,
        bbox_height,
    ):
        super().__init__(
            pixels=int(pixels),
            coverage=float(coverage),
            centroid_x=float(centroid_x),
            centroid_y=float(centroid_y),
            bbox_x=float(bbox_x),
            bbox_y=float(bbox_y),
            bbox_width=float(bbox_width),
            bbox_height=float(bbox_height),
        )


def hsv_range_around(
    h,
    s,
    v,
    hue_tolerance=PICK_HUE_TOLERANCE,
    sv_tolerance=PICK_SV_TOLERANCE,
):
    """Return an HSV range around one sample pixel.

    The result is ``(h_min, h_max, s_min, s_max, v_min, v_max)``.  When the
    hue interval crosses 0/179, ``h_min > h_max`` encodes the wrap-around
    selection understood by the tool.
    """
    h = max(0, min(int(h), 179))
    s = max(0, min(int(s), 255))
    v = max(0, min(int(v), 255))

    hue_tol = max(0, int(hue_tolerance))
    if hue_tol >= 90:
        h_min, h_max = 0, 179
    else:
        h_min = (h - hue_tol) % 180
        h_max = (h + hue_tol) % 180

    sv_tol = max(0, int(sv_tolerance))
    return (
        h_min,
        h_max,
        max(0, s - sv_tol),
        min(255, s + sv_tol),
        max(0, v - sv_tol),
        min(255, v + sv_tol),
    )


def sample_hsv(data, x, y):
    """Return the OpenCV ``(H, S, V)`` triplet for a pixel of a uint8 image.

    Grayscale pixels are treated as neutral colour (H=0, S=0, V=intensity).
    """
    if data.ndim == 2:
        return 0, 0, int(data[y, x])
    if data.shape[2] == 1:
        return 0, 0, int(data[y, x, 0])
    pixel = np.asarray(data[y, x, :3], dtype=np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[0]), int(hsv[1]), int(hsv[2])


def _color_image_error(data):
    """Return why ``data`` cannot be segmented as a colour image, or None."""
    if data.dtype != np.uint8:
        return "Color Range requires an 8-bit image"
    if data.ndim == 3 and data.shape[2] not in (1, 3, 4):
        return "Color Range requires a 1-, 3- or 4-channel image"
    return None


def _to_bgr(data):
    if data.ndim == 2:
        return cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    channels = data.shape[2]
    if channels == 1:
        return cv2.cvtColor(data[:, :, 0], cv2.COLOR_GRAY2BGR)
    if channels == 4:
        return cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
    return data


def _odd_kernel(value):
    size = int(value or 0)
    if size <= 1:
        return 0
    return size if size % 2 else size + 1


def _morph_kernel(value, shape_name):
    size = _odd_kernel(value)
    if size == 0:
        return None
    shape = _MORPH_SHAPES.get(shape_name, cv2.MORPH_ELLIPSE)
    return cv2.getStructuringElement(shape, (size, size))


def _hsv_mask(hsv, params):
    h_min = max(0, min(int(params.get("h_min", 0)), 179))
    h_max = max(0, min(int(params.get("h_max", 179)), 179))
    s_min = max(0, min(int(params.get("s_min", 0)), 255))
    s_max = max(0, min(int(params.get("s_max", 255)), 255))
    v_min = max(0, min(int(params.get("v_min", 0)), 255))
    v_max = max(0, min(int(params.get("v_max", 255)), 255))

    # Hue wraps by design when h_min > h_max; S and V cannot wrap, so an
    # inverted S/V range simply selects nothing.
    if s_min > s_max or v_min > v_max:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)

    low = np.array((h_min, s_min, v_min), dtype=np.uint8)
    high = np.array((h_max, s_max, v_max), dtype=np.uint8)
    if h_min <= h_max:
        return cv2.inRange(hsv, low, high)

    high_end = np.array((179, s_max, v_max), dtype=np.uint8)
    low_start = np.array((0, s_min, v_min), dtype=np.uint8)
    part_high = cv2.inRange(hsv, low, high_end)
    part_low = cv2.inRange(hsv, low_start, high)
    return cv2.bitwise_or(part_high, part_low)


def _mask_statistics(mask_roi, roi, mask_full):
    """Return ``(pixels, coverage, centroid, bbox)`` in image coordinates."""
    height, width = mask_roi.shape[:2]
    pixels = int(cv2.countNonZero(mask_roi))
    area = int(height * width)
    coverage = float(pixels / area) if area else 0.0
    if pixels == 0:
        return pixels, coverage, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)

    rows = np.flatnonzero(np.any(mask_roi, axis=1))
    cols = np.flatnonzero(np.any(mask_roi, axis=0))
    x0, x1 = int(cols[0]), int(cols[-1])
    y0, y1 = int(rows[0]), int(rows[-1])

    moments = cv2.moments(mask_roi, binaryImage=True)
    if moments["m00"]:
        local_cx = moments["m10"] / moments["m00"]
        local_cy = moments["m01"] / moments["m00"]
    else:
        local_cx = (x0 + x1) / 2.0
        local_cy = (y0 + y1) / 2.0

    M_inv = roi.get("M_inv")
    if M_inv is None:
        origin_x = float(roi["ax"])
        origin_y = float(roi["ay"])
        centroid = (local_cx + origin_x, local_cy + origin_y)
        bbox = (
            x0 + origin_x,
            y0 + origin_y,
            float(x1 - x0 + 1),
            float(y1 - y0 + 1),
        )
        return pixels, coverage, centroid, bbox

    centroid = (
        float(M_inv[0, 0] * local_cx + M_inv[0, 1] * local_cy + M_inv[0, 2]),
        float(M_inv[1, 0] * local_cx + M_inv[1, 1] * local_cy + M_inv[1, 2]),
    )
    # For a rotated ROI, transforming the local bounding-box corners would
    # over-estimate the box of non-rectangular regions.  Read the exact box
    # from the already-composited mask, restricted to the ROI's bounding
    # region so a huge frame is never scanned.
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    mapped = corners @ M_inv[:, :2].T + M_inv[:, 2]
    h_img, w_img = mask_full.shape[:2]
    rx0 = max(0, int(np.floor(mapped[:, 0].min())))
    ry0 = max(0, int(np.floor(mapped[:, 1].min())))
    rx1 = min(w_img, int(np.ceil(mapped[:, 0].max())) + 1)
    ry1 = min(h_img, int(np.ceil(mapped[:, 1].max())) + 1)
    if rx1 <= rx0 or ry1 <= ry0:
        bbox = (0.0, 0.0, 0.0, 0.0)
    else:
        sub = mask_full[ry0:ry1, rx0:rx1]
        full_rows = np.flatnonzero(np.any(sub, axis=1))
        full_cols = np.flatnonzero(np.any(sub, axis=0))
        if full_rows.size and full_cols.size:
            bx0 = rx0 + int(full_cols[0])
            by0 = ry0 + int(full_rows[0])
            bbox = (
                float(bx0),
                float(by0),
                float(int(full_cols[-1]) - int(full_cols[0]) + 1),
                float(int(full_rows[-1]) - int(full_rows[0]) + 1),
            )
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)
    return pixels, coverage, centroid, bbox


@register_tool(prefix="[CRNG]", default_name="Color Range", group="Processing")
class ColorRange(BaseTool):
    input_port_types = {"input image": IMAGE}
    output_port_types = {
        "output image": IMAGE,
        "binary mask": IMAGE,
        "results": RESULTS,
    }

    def __init__(self, name="Color Range"):
        super().__init__(name)
        self.params = {
            "h_min": 0,
            "h_max": 179,
            "s_min": 0,
            "s_max": 255,
            "v_min": 0,
            "v_max": 255,
            "roi": [0, 0, 0, 0, 0],
            "blur_kernel": 0,
            "open_kernel": 0,
            "close_kernel": 0,
            "morph_shape": "Ellipse",
            "invert": False,
            "output_mode": "Full Image",
            "show_search_roi": True,
            "show_mask_overlay": True,
            "mask_overlay_alpha": DEFAULT_MASK_OVERLAY_ALPHA,
            "mask_overlay_color": list(DEFAULT_MASK_OVERLAY_COLOR),
            "show_bbox": True,
            "show_centroid": True,
            "show_labels": True,
            "copy_overlays_to_input": True,
        }
        self.inputs = {"input image": None}
        self.outputs = {
            "output image": None,
            "binary mask": None,
            "results": ToolResults(),
        }

    def run(self, advance=False):
        self.outputs["output image"] = None
        self.outputs["binary mask"] = None
        self.outputs["results"] = ToolResults()

        img_input = self.inputs.get("input image")
        problem = image_input_error(img_input)
        if problem:
            self.set_error(problem)
            self.data_changed.emit()
            return

        img = (
            img_input
            if isinstance(img_input, VisionImage)
            else VisionImage.from_array(img_input)
        )
        roi = extract_roi(img, self.params.get("roi") or [0, 0, 0, 0, 0])
        roi_src = roi["roi_src"]

        problem = _color_image_error(roi_src)
        if problem:
            self.set_error(problem)
            self.data_changed.emit()
            return

        bgr = _to_bgr(roi_src)
        blur_kernel = _odd_kernel(self.params.get("blur_kernel", 0))
        if blur_kernel:
            bgr = cv2.GaussianBlur(bgr, (blur_kernel, blur_kernel), 0)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        mask_roi = _hsv_mask(hsv, self.params)
        shape_name = self.params.get("morph_shape", "Ellipse")
        open_kernel = _morph_kernel(self.params.get("open_kernel", 0), shape_name)
        if open_kernel is not None:
            mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, open_kernel)
        close_kernel = _morph_kernel(self.params.get("close_kernel", 0), shape_name)
        if close_kernel is not None:
            mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, close_kernel)
        if bool(self.params.get("invert", False)):
            mask_roi = cv2.bitwise_not(mask_roi)

        mask_full = composite_mask_to_full(mask_roi, roi)
        pixels, coverage, centroid, bbox = _mask_statistics(
            mask_roi, roi, mask_full
        )
        result = ColorRangeResult(
            pixels=pixels,
            coverage=coverage,
            centroid_x=centroid[0],
            centroid_y=centroid[1],
            bbox_x=bbox[0],
            bbox_y=bbox[1],
            bbox_width=bbox[2],
            bbox_height=bbox[3],
        )

        vision_img = VisionImage(
            img.data,
            x=img.x,
            y=img.y,
            angle=img.angle,
            scale_x=img.scale_x,
            scale_y=img.scale_y,
            scale_z=img.scale_z,
            offset_z=img.offset_z,
        )
        vision_img.inherit_overlays_from(img)
        propagate_3d(img, vision_img, regenerate=False)
        layer = vision_img.get_overlay_layer("default", source_tool=self.name)
        layer.elements = [
            element
            for element in layer.elements
            if getattr(element, "source_tool", None) != self.name
        ]

        is_roi_only = (
            self.params.get("output_mode", "Full Image") == "ROI Only"
        )
        if not is_roi_only and pixels > 0:
            self._draw_mask_overlay(layer, mask_full, (0.0, 0.0))
        self._draw_search_roi(layer, roi)
        if pixels > 0:
            self._draw_results(layer, result)

        if is_roi_only:
            roi_out = create_roi_only_output(
                roi,
                roi_src,
                vision_img,
                self.name,
                roi["ax"],
                roi["ay"],
            )
            # create_roi_only_output drops ROI primitives; rebuild our own
            # prefix (mask overlay, result bbox) before the point/label
            # elements so the crop stays aligned and readable.
            out_layer = roi_out.get_overlay_layer(
                "default", source_tool=self.name
            )
            own_elements = list(out_layer.elements)
            out_layer.elements.clear()
            if pixels > 0:
                self._draw_mask_overlay(out_layer, mask_roi, (0.0, 0.0))
            if pixels > 0 and self.params.get("show_bbox", True):
                bbox_element = next(
                    (
                        element
                        for element in layer.elements
                        if element.source_tool == self.name
                        and element.ref_id == "color_bbox"
                    ),
                    None,
                )
                if bbox_element is not None:
                    M_fwd = roi.get("M_fwd")
                    if M_fwd is not None:
                        transformed = bbox_element.affine_transform(M_fwd)
                    else:
                        transformed = bbox_element.transform(
                            -roi["ax"], -roi["ay"], 0
                        )
                    out_layer.elements.append(transformed)
            out_layer.elements.extend(own_elements)
            self.outputs["output image"] = roi_out
        else:
            self.outputs["output image"] = vision_img

        self.outputs["binary mask"] = VisionImage(mask_full)
        self.outputs["results"] = ToolResults([result])
        self._copy_overlays_to_input(vision_img, img)
        self.data_changed.emit()

    def _mask_overlay_alpha(self):
        try:
            alpha = float(
                self.params.get(
                    "mask_overlay_alpha", DEFAULT_MASK_OVERLAY_ALPHA
                )
            )
        except (TypeError, ValueError):
            alpha = DEFAULT_MASK_OVERLAY_ALPHA
        if not math.isfinite(alpha):
            alpha = DEFAULT_MASK_OVERLAY_ALPHA
        return max(0.0, min(alpha, 1.0))

    def _mask_overlay_color(self):
        raw = self.params.get(
            "mask_overlay_color", DEFAULT_MASK_OVERLAY_COLOR
        )
        if not isinstance(raw, (list, tuple, np.ndarray)):
            return DEFAULT_MASK_OVERLAY_COLOR
        try:
            values = [max(0, min(int(v), 255)) for v in list(raw)[:3]]
        except (TypeError, ValueError):
            return DEFAULT_MASK_OVERLAY_COLOR
        if len(values) < 3:
            return DEFAULT_MASK_OVERLAY_COLOR
        return tuple(values)

    def _draw_mask_overlay(self, layer, mask, origin):
        if not bool(self.params.get("show_mask_overlay", True)):
            return
        alpha = self._mask_overlay_alpha()
        if alpha <= 0.0:
            return
        layer.add_mask(
            mask,
            origin=origin,
            color=self._mask_overlay_color(),
            fill_alpha=alpha,
            ref_id="color_mask",
        )

    def _draw_search_roi(self, layer, roi):
        if not self.params.get("show_search_roi", True):
            return
        if roi["is_full_img"] or roi["aw"] <= 0 or roi["ah"] <= 0:
            return
        aw, ah = float(roi["aw"]), float(roi["ah"])
        M_inv = roi.get("M_inv")
        if M_inv is not None:
            cx_w = aw / 2.0
            cy_w = ah / 2.0
            abs_cx = M_inv[0, 0] * cx_w + M_inv[0, 1] * cy_w + M_inv[0, 2]
            abs_cy = M_inv[1, 0] * cx_w + M_inv[1, 1] * cy_w + M_inv[1, 2]
            rx, ry = abs_cx - aw / 2.0, abs_cy - ah / 2.0
        else:
            rx, ry = float(roi["ax"]), float(roi["ay"])
        layer.add_roi(
            [rx, ry, aw, ah, float(roi["abs_angle"])],
            color=(255, 128, 0),
            thickness=2,
            ref_id="search_roi",
        )

    def _draw_results(self, layer, result):
        if self.params.get("show_bbox", True):
            layer.add_roi(
                [
                    result.bbox_x,
                    result.bbox_y,
                    result.bbox_width,
                    result.bbox_height,
                    0.0,
                ],
                color=(0, 255, 0),
                thickness=2,
                ref_id="color_bbox",
            )
        if self.params.get("show_centroid", True):
            layer.add_point(
                (result.centroid_x, result.centroid_y),
                color=(0, 0, 255),
                radius=5,
                ref_id="color_centroid",
            )
        if self.params.get("show_labels", True):
            layer.add_text(
                f"{result.pixels} px  {result.coverage * 100.0:.1f}%",
                (result.centroid_x + 10.0, result.centroid_y - 8.0),
                color=(255, 255, 0),
                font_scale=0.5,
                thickness=1,
            )

    def get_config_widget(self):
        from .config import ColorRangeConfig

        return ColorRangeConfig(self)
