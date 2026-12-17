"""Image File Writer — save images, calibrated FCD depth, PLY clouds and results."""

from datetime import datetime
import csv
import json
import math
import os
from pathlib import Path
import re

import cv2
import numpy as np

from falcocv.core.depth_format import save_depth_fcd
from falcocv.core.pointcloud_utils import (
    generate_pointcloud,
    intensity_colors,
    save_ply,
)
from falcocv.core.port_types import IMAGE, RESULTS
from falcocv.core.tool_base import BaseTool
from falcocv.core.tool_inputs import image_input_error
from falcocv.core.tool_registry import register_tool
from falcocv.core.vision_image import VisionImage

FORMAT_EXTENSIONS = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "FCD": ".fcd",
    "PLY": ".ply",
}
OVERWRITE_MODES = ("Auto-increment", "Overwrite")
RESULTS_FORMATS = ("JSON", "CSV")

_BAD_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f\s]+')


def _normalize_format(value):
    text = str(value or "PNG").strip().upper()
    aliases = {"JPG": "JPEG", "TIF": "TIFF"}
    text = aliases.get(text, text)
    if text not in FORMAT_EXTENSIONS:
        raise ValueError(f"Unknown image format: {value!r}")
    return text


def _normalize_overwrite(value):
    text = str(value or "Auto-increment").strip().lower().replace("_", "-")
    if text in ("overwrite", "replace"):
        return "Overwrite"
    if text in ("auto-increment", "increment", "auto"):
        return "Auto-increment"
    raise ValueError(f"Unknown overwrite mode: {value!r}")


def _normalize_results_format(value):
    text = str(value or "JSON").strip().upper()
    if text not in RESULTS_FORMATS:
        raise ValueError(f"Unknown results format: {value!r}")
    return text


def _sanitize_filename_part(value):
    text = _BAD_FILENAME_CHARS.sub("_", str(value)).strip().rstrip(". ")
    return text or "file"


def render_filename_template(
    template,
    *,
    tool_name="Image File Writer",
    counter=1,
    timestamp=None,
    width=0,
    height=0,
):
    """Render the filename template (without extension)."""
    template = str(template or "").strip()
    if not template:
        raise ValueError("Filename template is empty")
    now = timestamp if isinstance(timestamp, datetime) else datetime.now()
    values = {
        "tool": _sanitize_filename_part(tool_name),
        "name": _sanitize_filename_part(tool_name),
        "counter": int(counter),
        "width": int(width),
        "height": int(height),
        "date": now.strftime("%Y%m%d"),
        "time": now.strftime("%H%M%S"),
        "timestamp": now.strftime("%Y%m%d_%H%M%S_%f"),
    }
    try:
        rendered = template.format_map(values)
    except KeyError as exc:
        raise ValueError(f"Unknown filename token: {exc.args[0]!r}") from exc
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Invalid filename template: {exc}") from exc
    rendered = rendered.strip()
    if not rendered:
        raise ValueError("Filename template produced an empty name")
    if "/" in rendered or "\\" in rendered or rendered in (".", ".."):
        raise ValueError(
            "Filename template must produce a file name without path separators"
        )
    if "\x00" in rendered:
        raise ValueError("Filename template contains a null character")
    return rendered


def depth_to_raw_uint16(data):
    """Convert a single-channel depth image to FCD raw uint16 counts."""
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError("FCD requires a single-channel depth image")
    if arr.dtype.kind not in "uif":
        raise ValueError(
            f"FCD requires a numeric single-channel depth image, got {arr.dtype}"
        )
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in "ui":
        if arr.size and int(arr.max()) > 65535:
            raise ValueError(
                "Depth values exceed FCD uint16 raw range (0..65535)"
            )
        out = np.zeros(arr.shape, dtype=np.uint16)
        positive = arr > 0
        if np.any(positive):
            out[positive] = arr[positive].astype(np.uint16)
        return out

    finite = np.isfinite(arr)
    positive = finite & (arr > 0)
    if np.any(positive):
        max_value = float(arr[positive].max())
        if max_value > 65535.0:
            raise ValueError(
                "Depth values exceed FCD uint16 raw range (0..65535)"
            )
    out = np.zeros(arr.shape, dtype=np.uint16)
    if np.any(positive):
        rounded = np.rint(arr[positive])
        out[positive] = np.clip(rounded, 0, 65535).astype(np.uint16)
    return out


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _result_rows(results):
    if results is None:
        return None
    if not isinstance(results, (list, tuple)):
        raise ValueError("results input must be a ToolResults collection")
    rows = []
    for result in results:
        if hasattr(result, "items"):
            try:
                rows.append({str(k): v for k, v in result.items()})
                continue
            except TypeError:
                pass
        if isinstance(result, dict):
            rows.append({str(k): v for k, v in result.items()})
        else:
            rows.append({"value": result})
    return rows


def _write_atomic_text(path, writer):
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as handle:
            writer(handle)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def _write_results_json(path, payload):
    _write_atomic_text(
        path,
        lambda handle: json.dump(payload, handle, indent=2, ensure_ascii=False),
    )


def _write_results_csv(path, rows):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    def _writer(handle):
        if not fieldnames:
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {}
            for key in fieldnames:
                value = _jsonable(row.get(key))
                if isinstance(value, (dict, list, tuple)):
                    flat[key] = json.dumps(value, ensure_ascii=False)
                elif value is None:
                    flat[key] = ""
                else:
                    flat[key] = value
            writer.writerow(flat)

    _write_atomic_text(path, _writer)


def _write_image_atomic(path, data, fmt, jpeg_quality):
    tmp = path.with_name(path.name + ".tmp" + FORMAT_EXTENSIONS[fmt])
    params = []
    if fmt == "JPEG":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    try:
        ok = cv2.imwrite(str(tmp), data, params)
        if not ok:
            raise RuntimeError(f"OpenCV could not write {path.name}")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def _write_ply_atomic(path, points, colors):
    tmp = path.with_name(path.name + ".tmp")
    try:
        save_ply(str(tmp), points, colors=colors)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


@register_tool(prefix="[SAVE]", default_name="Image File Writer", group="Processing")
class ImageFileWriter(BaseTool):
    input_port_types = {"input image": IMAGE, "results": RESULTS}
    output_port_types = {"output image": IMAGE}

    def __init__(self, name="Image File Writer"):
        super().__init__(name)
        self.params = {
            "directory": "",
            "filename_template": "{tool}_{counter:06d}",
            "format": "PNG",
            "jpeg_quality": 95,
            "overwrite_mode": "Auto-increment",
            "create_directories": True,
            "save_overlays": False,
            "save_results": True,
            "results_format": "JSON",
            "ply_colors": True,
            "ply_target_points": 1_000_000,
        }
        self.inputs = {"input image": None, "results": None}
        self.outputs = {"output image": None}
        self._counter = 0
        self.last_saved_path = None

    def run(self, advance=False):
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - surface the failure in the tool
            if isinstance(exc, ValueError) and str(exc).startswith("Input image"):
                self.set_error(str(exc))
            else:
                self.set_error(
                    f"Image file writer failed: {type(exc).__name__}: {exc}"
                )
        finally:
            self.data_changed.emit()

    def _prepare_ply_cloud(self, img, params):
        colors_wanted = bool(params.get("ply_colors", True))
        existing = getattr(img, "_3d_data", None)
        if isinstance(existing, dict) and existing.get("points") is not None:
            points = np.asarray(existing["points"], dtype=np.float32)
            if points.ndim != 2 or points.shape[1:2] != (3,):
                raise ValueError("3D point cloud points must have shape (N, 3)")
            colors = existing.get("colors")
            if colors is not None:
                colors = np.asarray(colors, dtype=np.uint8)
                if colors.shape != (len(points), 3):
                    colors = None
            if colors_wanted and colors is None:
                intensity = existing.get("intensity")
                if intensity is not None and len(intensity) == len(points):
                    colors = intensity_colors(intensity, "TURBO")
            if not colors_wanted:
                colors = None
            return points, colors

        data = img.data
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.dtype.kind not in "uif":
            raise ValueError(
                "PLY export requires a depth image or 3D point cloud"
            )
        try:
            target = int(params.get("ply_target_points", 1_000_000))
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid PLY target point count") from exc
        cloud = generate_pointcloud(
            data,
            float(img.scale_x),
            float(img.scale_y),
            float(img.scale_z),
            float(img.offset_z),
            target_points=max(0, target),
            zero_as_invalid=True,
            colormap="TURBO" if colors_wanted else "",
            compute_bbox=False,
        )
        points = np.asarray(cloud["points"], dtype=np.float32)
        colors = (
            np.asarray(cloud["colors"], dtype=np.uint8)
            if colors_wanted and cloud.get("colors") is not None
            else None
        )
        return points, colors

    def _prepare_image(self, img, fmt, params):
        data = img.data
        depth_like = data.ndim == 2 and data.dtype != np.uint8
        if fmt == "FCD":
            return "fcd", depth_to_raw_uint16(data)
        if depth_like:
            if fmt not in ("PNG", "TIFF"):
                raise ValueError(
                    "Depth images require PNG, TIFF or FCD; "
                    f"{fmt} cannot store raw depth"
                )
            return "image", depth_to_raw_uint16(data)
        if fmt in ("JPEG", "BMP") and data.dtype != np.uint8:
            raise ValueError(
                f"{fmt} requires an 8-bit image; use PNG, TIFF or FCD"
            )
        if fmt in ("PNG", "TIFF") and data.dtype not in (np.uint8, np.uint16):
            raise ValueError(
                f"Unsupported image dtype {data.dtype}; use FCD for depth data"
            )
        save_data = data
        if (
            bool(params.get("save_overlays", False))
            and isinstance(img, VisionImage)
            and data.dtype == np.uint8
        ):
            save_data = img.render_overlays()
        if fmt == "JPEG" and save_data.ndim == 3 and save_data.shape[2] == 4:
            save_data = cv2.cvtColor(save_data, cv2.COLOR_BGRA2BGR)
        return "image", save_data

    def _target_paths(self, directory, base, fmt, extra_exts, overwrite):
        def all_paths(name):
            paths = [directory / (name + FORMAT_EXTENSIONS[fmt])]
            for ext in extra_exts:
                paths.append(directory / (name + ext))
            return paths

        paths = all_paths(base)
        if overwrite or not any(p.exists() for p in paths):
            return paths
        for index in range(1, 100000):
            candidate = f"{base}_{index:03d}"
            paths = all_paths(candidate)
            if not any(p.exists() for p in paths):
                return paths
        raise RuntimeError("Could not choose a unique output filename")

    def _run(self):
        self.last_saved_path = None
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
        self.outputs["output image"] = img

        params = self.params
        fmt = _normalize_format(params.get("format", "PNG"))
        overwrite_mode = _normalize_overwrite(
            params.get("overwrite_mode", "Auto-increment")
        )
        results_format = _normalize_results_format(
            params.get("results_format", "JSON")
        )
        raw_directory = str(params.get("directory", "") or "").strip()
        if not raw_directory:
            raise ValueError("Output directory is empty")
        directory = Path(
            os.path.expandvars(os.path.expanduser(raw_directory))
        )
        create_dirs = bool(params.get("create_directories", True))
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"Output path is not a directory: {directory}")
        if not directory.is_dir():
            if not create_dirs:
                raise ValueError(f"Output directory does not exist: {directory}")
            directory.mkdir(parents=True, exist_ok=True)

        height, width = img.data.shape[:2]
        counter = self._counter + 1
        base = render_filename_template(
            params.get("filename_template", "{tool}_{counter:06d}"),
            tool_name=self.name,
            counter=counter,
            width=width,
            height=height,
        )

        results_input = self.inputs.get("results")
        save_results = bool(params.get("save_results", True))
        result_rows = None
        results_ext = None
        if save_results and results_input is not None:
            result_rows = _result_rows(results_input)
            results_ext = ".json" if results_format == "JSON" else ".csv"

        ply_cloud = None
        if fmt == "PLY":
            ply_cloud = self._prepare_ply_cloud(img, params)
            image_kind, image_payload = None, None
        else:
            image_kind, image_payload = self._prepare_image(img, fmt, params)

        extra_exts = []
        if results_ext is not None:
            extra_exts.append(results_ext)
        paths = self._target_paths(
            directory,
            base,
            fmt,
            extra_exts,
            overwrite_mode == "Overwrite",
        )
        primary_path = paths[0]
        results_path = paths[1] if results_ext is not None else None

        if fmt == "PLY":
            points, colors = ply_cloud
            _write_ply_atomic(primary_path, points, colors)
        elif image_kind == "fcd":
            save_depth_fcd(
                primary_path,
                image_payload,
                metadata={
                    "x_res": float(getattr(img, "scale_x", 1.0)),
                    "y_res": float(getattr(img, "scale_y", 1.0)),
                    "z_scale": float(getattr(img, "scale_z", 1.0)),
                    "z_offset": float(getattr(img, "offset_z", 0.0)),
                },
            )
        else:
            jpeg_quality = int(params.get("jpeg_quality", 95) or 95)
            jpeg_quality = max(1, min(jpeg_quality, 100))
            _write_image_atomic(
                primary_path, image_payload, fmt, jpeg_quality
            )

        if results_path is not None:
            if results_format == "JSON":
                payload = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "tool": self.name,
                    "file": primary_path.name,
                    "format": fmt,
                    "width": int(width),
                    "height": int(height),
                    "fixture": {
                        "x": float(getattr(img, "x", 0.0)),
                        "y": float(getattr(img, "y", 0.0)),
                        "angle": float(getattr(img, "angle", 0.0)),
                    },
                    "calibration": {
                        "scale_x": float(getattr(img, "scale_x", 1.0)),
                        "scale_y": float(getattr(img, "scale_y", 1.0)),
                        "scale_z": float(getattr(img, "scale_z", 1.0)),
                        "offset_z": float(getattr(img, "offset_z", 0.0)),
                    },
                    "results": [
                        {k: _jsonable(v) for k, v in row.items()}
                        for row in result_rows
                    ],
                }
                if fmt == "PLY":
                    payload["point_count"] = int(len(ply_cloud[0]))
                _write_results_json(results_path, payload)
            else:
                _write_results_csv(results_path, result_rows)

        self._counter = counter
        self.last_saved_path = str(primary_path)

    def get_config_widget(self):
        from .config import ImageFileWriterConfig

        return ImageFileWriterConfig(self)
