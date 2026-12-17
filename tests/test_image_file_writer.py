"""Image File Writer: formats, FCD, PLY, sidecars and passthrough."""

import csv
from datetime import datetime
import json

import cv2
import numpy as np
import pytest

from falcocv.core.depth_format import load_depth_fcd_with_metadata
from falcocv.core.pointcloud_utils import (
    generate_pointcloud,
    load_ply,
)
from falcocv.core.tool_base import ToolResult, ToolResults
from falcocv.core.vision_image import VisionImage
from falcocv.tools.depth_range_loader.logic import DepthRangeLoader
from falcocv.tools.image_file_writer.logic import (
    ImageFileWriter,
    depth_to_raw_uint16,
    render_filename_template,
)


def _make_tool(**params):
    tool = ImageFileWriter()
    tool.params.update(params)
    return tool


def _run(tool, image, results=None):
    tool.inputs["input image"] = image
    tool.inputs["results"] = results
    tool.run()
    return tool.outputs["output image"]


def test_render_filename_tokens_and_validation():
    stamp = datetime(2026, 1, 2, 3, 4, 5, 123456)
    rendered = render_filename_template(
        "{name}_{counter:06d}_{width}x{height}_{date}_{time}_{timestamp}",
        tool_name="My Tool/A",
        counter=7,
        timestamp=stamp,
        width=640,
        height=480,
    )
    assert rendered == (
        "My_Tool_A_000007_640x480_20260102_030405_20260102_030405_123456"
    )

    with pytest.raises(ValueError, match="Unknown filename token"):
        render_filename_template("{bogus}", counter=1)
    with pytest.raises(ValueError, match="path separators"):
        render_filename_template("../evil", counter=1)
    with pytest.raises(ValueError, match="empty"):
        render_filename_template("   ", counter=1)


def test_png_save_increments_counter_and_passes_image_through(tmp_path):
    image = np.zeros((12, 20, 3), np.uint8)
    image[2, 3] = (10, 20, 30)
    vision = VisionImage(image)
    tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="{tool}_{counter:06d}",
    )
    out = _run(tool, vision)

    first = tmp_path / "Image_File_Writer_000001.png"
    assert tool.last_error is None
    assert first.is_file()
    assert out is vision
    assert out.data is image
    assert tool.last_saved_path == str(first)
    assert np.array_equal(
        cv2.imread(str(first), cv2.IMREAD_UNCHANGED), image
    )

    tool.run()
    second = tmp_path / "Image_File_Writer_000002.png"
    assert second.is_file()
    assert tool.last_saved_path == str(second)


@pytest.mark.parametrize("fmt", ["PNG", "BMP", "TIFF", "JPEG"])
def test_standard_image_formats(tmp_path, fmt):
    image = np.zeros((10, 16, 3), np.uint8)
    image[2:6, 3:9] = (0, 180, 240)
    tool = _make_tool(
        directory=str(tmp_path),
        format=fmt,
        filename_template="frame",
        jpeg_quality=85,
    )
    _run(tool, VisionImage(image))

    assert tool.last_error is None
    ext = {"PNG": ".png", "BMP": ".bmp", "TIFF": ".tiff", "JPEG": ".jpg"}[fmt]
    path = tmp_path / f"frame{ext}"
    assert path.is_file()
    decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == image.shape


def test_overwrite_and_auto_increment_modes(tmp_path):
    first_image = np.full((2, 2), 1, np.uint8)
    second_image = np.full((2, 2), 2, np.uint8)
    tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="sample",
        overwrite_mode="Auto-increment",
    )
    _run(tool, VisionImage(first_image))
    _run(tool, VisionImage(second_image))
    assert (tmp_path / "sample.png").is_file()
    assert (tmp_path / "sample_001.png").is_file()
    assert np.array_equal(
        cv2.imread(str(tmp_path / "sample.png"), cv2.IMREAD_UNCHANGED),
        first_image,
    )

    overwrite = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="sample",
        overwrite_mode="Overwrite",
    )
    _run(overwrite, VisionImage(second_image))
    assert np.array_equal(
        cv2.imread(str(tmp_path / "sample.png"), cv2.IMREAD_UNCHANGED),
        second_image,
    )
    assert not list(tmp_path.glob("sample.tmp*"))


def test_auto_increment_checks_sidecar_collisions(tmp_path):
    (tmp_path / "shot_001.json").write_text("occupied")
    image = np.full((3, 3), 4, np.uint8)
    results = ToolResults([ToolResult(id=0)])
    tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="shot",
        results_format="JSON",
    )
    _run(tool, VisionImage(image), results=results)
    assert (tmp_path / "shot.png").is_file()
    assert (tmp_path / "shot.json").is_file()

    _run(tool, VisionImage(image), results=results)
    assert not (tmp_path / "shot_001.png").exists()
    assert (tmp_path / "shot_001.json").read_text() == "occupied"
    assert (tmp_path / "shot_002.png").is_file()
    assert (tmp_path / "shot_002.json").is_file()


def test_depth_to_raw_uint16_rules():
    raw = np.array([[0, 1, 65535]], np.uint16)
    assert np.array_equal(depth_to_raw_uint16(raw), raw)

    depth = np.array([[0.0, np.nan, np.inf, -3.0, 3.6, 65535.0]], np.float32)
    expected = np.array([[0, 0, 0, 0, 4, 65535]], np.uint16)
    assert np.array_equal(depth_to_raw_uint16(depth), expected)

    with pytest.raises(ValueError, match="exceed FCD uint16"):
        depth_to_raw_uint16(np.array([[65536.0]], np.float32))
    with pytest.raises(ValueError, match="single-channel"):
        depth_to_raw_uint16(np.zeros((4, 4, 3), np.float32))
    with pytest.raises(ValueError, match="numeric single-channel"):
        depth_to_raw_uint16(np.zeros((4, 4), bool))


def test_fcd_roundtrip_calibration_and_depth_loader(tmp_path):
    depth = np.array(
        [
            [0.0, 1.0, 2.4, np.nan],
            [-1.0, 3.6, 1024.0, 65535.0],
        ],
        np.float32,
    )
    vision = VisionImage(
        depth,
        x=1.5,
        y=2.5,
        angle=10.0,
        scale_x=0.1,
        scale_y=0.2,
        scale_z=0.05,
        offset_z=10.0,
    )
    vision.metadata.update(
        {
            "version": 1,
            "shape": [999, 999],
            "dtype": "stale",
            "compression": "stale",
            "payload_size": 999,
            "source": "input.fcd",
        }
    )
    tool = _make_tool(
        directory=str(tmp_path),
        format="FCD",
        filename_template="depth",
    )
    out = _run(tool, vision)
    path = tmp_path / "depth.fcd"

    assert tool.last_error is None
    assert path.is_file()
    assert out is vision
    raw, header = load_depth_fcd_with_metadata(path)
    assert raw.dtype == np.uint16
    assert np.array_equal(
        raw,
        np.array([[0, 1, 2, 0], [0, 4, 1024, 65535]], np.uint16),
    )
    assert header["version"] == 3
    assert header["compression"] == "lz4"
    assert header["shape"] == [2, 4]
    assert header["dtype"] == "<u2"
    assert "source" not in header
    calibration = header["calibration"]
    assert calibration == pytest.approx(
        {"x_res": 0.1, "y_res": 0.2, "z_scale": 0.05, "z_offset": 10.0}
    )

    loader = DepthRangeLoader()
    loader.params.update(
        {
            "mode": "File",
            "file_path": str(path),
            "generate_3d": True,
            "target_points": 100,
        }
    )
    loader.run()
    assert loader.last_error is None
    loaded = loader.outputs["output image"]
    assert loaded.data.dtype == np.float32
    assert np.array_equal(loaded.data, raw.astype(np.float32))
    assert (loaded.scale_x, loaded.scale_y, loaded.scale_z, loaded.offset_z) == pytest.approx(
        (0.1, 0.2, 0.05, 10.0)
    )
    assert loaded._3d_data is not None


def test_depth_png_and_tiff_save_uint16_raw_but_jpeg_and_color_fcd_error(tmp_path):
    depth = np.array([[1.2, 0.0], [np.nan, 7.6]], np.float32)
    for fmt, ext in (("PNG", ".png"), ("TIFF", ".tiff")):
        tool = _make_tool(
            directory=str(tmp_path),
            format=fmt,
            filename_template=f"raw_{fmt}",
        )
        _run(tool, VisionImage(depth))
        assert tool.last_error is None
        decoded = cv2.imread(
            str(tmp_path / f"raw_{fmt}{ext}"), cv2.IMREAD_UNCHANGED
        )
        assert decoded.dtype == np.uint16
        assert np.array_equal(
            decoded, np.array([[1, 0], [0, 8]], np.uint16)
        )

    jpeg = _make_tool(
        directory=str(tmp_path), format="JPEG", filename_template="bad_depth"
    )
    out = _run(jpeg, VisionImage(depth))
    assert out is not None
    assert "Depth images require PNG, TIFF or FCD" in jpeg.last_error
    assert not (tmp_path / "bad_depth.jpg").exists()

    color = np.zeros((5, 5, 3), np.uint8)
    fcd = _make_tool(
        directory=str(tmp_path), format="FCD", filename_template="bad_color"
    )
    out = _run(fcd, VisionImage(color))
    assert out is not None
    assert "FCD requires a single-channel depth image" in fcd.last_error
    assert not (tmp_path / "bad_color.fcd").exists()


def test_save_overlays_renders_copy_without_touching_input(tmp_path):
    image = np.zeros((20, 20, 3), np.uint8)
    vision = VisionImage(image)
    layer = vision.get_overlay_layer("default", source_tool="Test")
    layer.add_roi([5.0, 5.0, 10.0, 10.0, 0.0], color=(0, 0, 255), thickness=2)
    layer.add_point((10, 10), color=(0, 0, 255), radius=6)

    raw_tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="raw",
        save_overlays=False,
    )
    _run(raw_tool, vision)
    assert np.array_equal(
        cv2.imread(str(tmp_path / "raw.png"), cv2.IMREAD_UNCHANGED),
        image,
    )

    overlay_tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="annotated",
        save_overlays=True,
    )
    _run(overlay_tool, vision)
    annotated = cv2.imread(
        str(tmp_path / "annotated.png"), cv2.IMREAD_UNCHANGED
    )
    assert annotated is not None
    assert not np.array_equal(annotated, image)
    assert np.array_equal(vision.data, image)
    assert len(layer.elements) == 2


def test_results_json_and_csv_sidecars(tmp_path):
    image = np.zeros((8, 10, 3), np.uint8)
    vision = VisionImage(image, x=1.0, y=2.0, angle=5.0)
    results = ToolResults(
        [
            ToolResult(
                id=0,
                x=1.5,
                y=2,
                nested={"a": 1},
                arr=np.array([1, 2]),
            ),
            ToolResult(id=1, x=3.0, y=4.0, label="ok", ok=True),
        ]
    )

    json_tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="json_res",
        results_format="JSON",
    )
    _run(json_tool, vision, results=results)
    json_path = tmp_path / "json_res.json"
    assert json_path.is_file()
    payload = json.loads(json_path.read_text())
    assert payload["file"] == "json_res.png"
    assert payload["format"] == "PNG"
    assert payload["width"] == 10 and payload["height"] == 8
    assert payload["fixture"] == pytest.approx(
        {"x": 1.0, "y": 2.0, "angle": 5.0}
    )
    assert payload["calibration"]["scale_x"] == 1.0
    assert len(payload["results"]) == 2
    assert payload["results"][0]["x"] == 1.5
    assert payload["results"][0]["nested"] == {"a": 1}
    assert payload["results"][0]["arr"] == [1, 2]
    assert payload["results"][1]["ok"] is True

    csv_tool = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="csv_res",
        results_format="CSV",
    )
    _run(csv_tool, vision, results=results)
    csv_path = tmp_path / "csv_res.csv"
    assert csv_path.is_file()
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["id"] == "0"
    assert rows[0]["x"] == "1.5"
    assert rows[0]["nested"] == '{"a": 1}'
    assert rows[0]["arr"] == "[1, 2]"
    assert rows[1]["label"] == "ok"

    no_results = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="none",
        save_results=True,
    )
    _run(no_results, vision, results=None)
    assert no_results.last_error is None
    assert not (tmp_path / "none.json").exists()

    bad_results = _make_tool(
        directory=str(tmp_path),
        format="PNG",
        filename_template="badres",
    )
    out = _run(bad_results, vision, results="not results")
    assert out is vision
    assert "ToolResults collection" in bad_results.last_error
    assert not (tmp_path / "badres.png").exists()


def test_ply_exports_existing_cloud_without_mutating(tmp_path):
    depth = np.ones((4, 5), np.float32)
    vision = VisionImage(depth)
    points = np.array(
        [[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32
    )
    intensity = np.array([10.0, 20.0, 30.0], np.float32)
    cloud = {
        "points": points,
        "intensity": intensity,
        "colors": None,
        "bbox_center": None,
        "bbox_size": None,
    }
    vision._3d_data = cloud

    tool = _make_tool(
        directory=str(tmp_path),
        format="PLY",
        filename_template="cloud",
        ply_colors=True,
        ply_target_points=1,
    )
    out = _run(tool, vision)
    path = tmp_path / "cloud.ply"
    assert tool.last_error is None
    assert path.is_file()
    assert tool.last_saved_path == str(path)
    assert not (tmp_path / "cloud.png").exists()
    assert out is vision
    assert out._3d_data is cloud
    assert cloud["colors"] is None

    loaded_points, normals, colors = load_ply(str(path))
    assert normals is None
    assert loaded_points == pytest.approx(points, abs=1e-4)
    assert colors is not None
    assert colors.shape == (3, 3)

    no_colors = _make_tool(
        directory=str(tmp_path),
        format="PLY",
        filename_template="cloud_gray",
        ply_colors=False,
    )
    _run(no_colors, vision)
    _, _, gray_colors = load_ply(str(tmp_path / "cloud_gray.ply"))
    assert gray_colors is None


def test_ply_generated_from_depth_and_results_sidecar_share_base(tmp_path):
    depth = np.full((4, 5), 2.0, np.float32)
    depth[0, 0] = 0.0
    vision = VisionImage(
        depth, scale_x=0.5, scale_y=0.25, scale_z=0.1, offset_z=1.0
    )
    results = ToolResults([ToolResult(id=0, value=42)])
    tool = _make_tool(
        directory=str(tmp_path),
        format="PLY",
        filename_template="frame",
        ply_colors=True,
        ply_target_points=0,
    )
    out = _run(tool, vision, results=results)

    assert tool.last_error is None
    assert out is vision
    assert vision._3d_data is None
    assert tool.last_saved_path == str(tmp_path / "frame.ply")
    assert (tmp_path / "frame.ply").is_file()
    assert (tmp_path / "frame.json").is_file()
    assert not (tmp_path / "frame.fcd").exists()

    expected_cloud = generate_pointcloud(
        depth,
        0.5,
        0.25,
        0.1,
        1.0,
        target_points=0,
        zero_as_invalid=True,
        colormap="TURBO",
        compute_bbox=False,
    )
    points, _, colors = load_ply(str(tmp_path / "frame.ply"))
    assert len(points) == 19
    assert points == pytest.approx(expected_cloud["points"], abs=1e-4)
    assert colors is not None
    assert colors.shape == (19, 3)

    payload = json.loads((tmp_path / "frame.json").read_text())
    assert payload["file"] == "frame.ply"
    assert payload["format"] == "PLY"
    assert payload["point_count"] == 19


def test_ply_subsampling_and_error_on_color_image(tmp_path):
    depth = np.ones((6, 8), np.float32)
    tool = _make_tool(
        directory=str(tmp_path),
        format="PLY",
        filename_template="sub",
        ply_colors=False,
        ply_target_points=10,
    )
    _run(tool, VisionImage(depth))
    points, _, _ = load_ply(str(tmp_path / "sub.ply"))
    assert 0 < len(points) <= 10

    color = np.zeros((8, 8, 3), np.uint8)
    bad = _make_tool(
        directory=str(tmp_path),
        format="PLY",
        filename_template="bad_ply",
    )
    out = _run(bad, VisionImage(color))
    assert out is not None
    assert "PLY export requires a depth image or 3D point cloud" in bad.last_error
    assert not (tmp_path / "bad_ply.png").exists()
    assert not (tmp_path / "bad_ply.ply").exists()


def test_passthrough_preserves_fixture_overlays_calibration_and_3d(tmp_path):
    image = np.zeros((6, 6, 3), np.uint8)
    vision = VisionImage(
        image,
        x=1.5,
        y=2.5,
        angle=33.0,
        scale_x=0.1,
        scale_y=0.2,
        scale_z=0.3,
        offset_z=4.0,
    )
    layer = vision.get_overlay_layer("default", source_tool="Upstream")
    layer.add_point((2.0, 3.0), ref_id="p0")
    cloud = {"points": np.zeros((1, 3), np.float32)}
    vision._3d_data = cloud
    vision._3d_cache_key = ("key",)
    tool = _make_tool(
        directory=str(tmp_path), format="PNG", filename_template="pass"
    )
    out = _run(tool, vision)

    assert out is vision
    assert out.data is image
    assert (out.x, out.y, out.angle) == pytest.approx((1.5, 2.5, 33.0))
    assert (out.scale_x, out.scale_y, out.scale_z, out.offset_z) == pytest.approx(
        (0.1, 0.2, 0.3, 4.0)
    )
    assert out._3d_data is cloud
    assert out._3d_cache_key == ("key",)
    assert out.overlay_layers["default"].elements[0].data["center"] == (2.0, 3.0)


def test_directory_validation_creation_and_input_error(tmp_path):
    tool = _make_tool()
    tool.run()
    assert tool.last_error == "Input image is missing"
    assert tool.outputs["output image"] is None

    image = np.zeros((4, 4), np.uint8)
    empty = _make_tool(directory="", format="PNG", filename_template="x")
    out = _run(empty, VisionImage(image))
    assert out is not None
    assert "Output directory is empty" in empty.last_error

    missing_dir = tmp_path / "nested" / "deeper"
    no_create = _make_tool(
        directory=str(missing_dir),
        format="PNG",
        filename_template="x",
        create_directories=False,
    )
    out = _run(no_create, VisionImage(image))
    assert out is not None
    assert "does not exist" in no_create.last_error
    assert not missing_dir.exists()

    create = _make_tool(
        directory=str(missing_dir),
        format="PNG",
        filename_template="x",
        create_directories=True,
    )
    _run(create, VisionImage(image))
    assert create.last_error is None
    assert (missing_dir / "x.png").is_file()

    blocked = tmp_path / "a_file"
    blocked.write_text("x")
    error_tool = _make_tool(
        directory=str(blocked), format="PNG", filename_template="x"
    )
    _run(error_tool, VisionImage(image))
    assert "not a directory" in error_tool.last_error

    invalid_format = _make_tool(
        directory=str(tmp_path), format="WEBP", filename_template="x"
    )
    _run(invalid_format, VisionImage(image))
    assert "Unknown image format" in invalid_format.last_error


def test_serialization_roundtrip_keeps_writer_params(tmp_path):
    tool = _make_tool(
        directory=str(tmp_path),
        filename_template="custom_{counter}",
        format="FCD",
        save_results=False,
        results_format="CSV",
        ply_colors=False,
        ply_target_points=0,
    )
    restored = ImageFileWriter("restored")
    restored.deserialize(tool.serialize())
    for key in (
        "directory",
        "filename_template",
        "format",
        "save_results",
        "results_format",
        "ply_colors",
        "ply_target_points",
    ):
        assert restored.params[key] == tool.params[key]
    assert restored.last_saved_path is None
