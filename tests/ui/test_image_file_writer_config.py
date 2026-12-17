"""Image File Writer configuration controls and viewer status."""

import numpy as np
import pytest

pytestmark = pytest.mark.ui

from falcocv.core.tool_base import ToolResult, ToolResults
from falcocv.core.vision_image import VisionImage
from falcocv.tools.image_file_writer.logic import ImageFileWriter
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog


def _open_dialog(qtbot, tool):
    dialog = ToolConfigDialog(tool)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    return dialog, dialog._config_widget


def test_writer_config_updates_params_and_controls(qtbot, tmp_path):
    tool = ImageFileWriter()
    tool.inputs["input image"] = VisionImage(
        np.zeros((12, 20, 3), np.uint8)
    )
    tool.inputs["results"] = ToolResults([ToolResult(id=0, value=7)])
    dialog, widget = _open_dialog(qtbot, tool)

    assert widget.record_selector.count() == 2
    assert widget.record_selector.itemData(0) == "input image"
    assert widget.record_selector.itemData(1) == "output image"
    assert widget.chk_save_results.text() == "Save results file (JSON/CSV)"
    assert "JSON or CSV" in widget.chk_save_results.toolTip()
    assert widget.lbl_results_format.text() == "Results file format:"

    widget.dir_edit.setText(str(tmp_path))
    assert tool.params["directory"] == str(tmp_path)
    widget.template_edit.setText("frame_{counter:04d}")
    assert tool.params["filename_template"] == "frame_{counter:04d}"
    assert "frame_0001.png" in widget.preview_label.text()

    assert widget.lbl_jpeg_quality.isHidden()
    assert widget.jpeg_quality_spin.isHidden()
    assert not widget.chk_save_overlays.isHidden()
    assert not widget.results_format_widget.isHidden()
    assert widget.ply_group.isHidden()

    widget.chk_save_overlays.setChecked(True)
    assert tool.params["save_overlays"] is True
    widget.combo_format.setCurrentText("FCD")
    assert tool.params["format"] == "FCD"
    assert widget.chk_save_overlays.isHidden()
    assert tool.params["save_overlays"] is True
    assert widget.ply_group.isHidden()
    assert "frame_0001.fcd" in widget.preview_label.text()

    widget.combo_format.setCurrentText("JPEG")
    assert not widget.chk_save_overlays.isHidden()
    assert not widget.lbl_jpeg_quality.isHidden()
    assert not widget.jpeg_quality_spin.isHidden()
    assert widget.ply_group.isHidden()
    widget.jpeg_quality_spin.setValue(80)
    assert tool.params["jpeg_quality"] == 80
    for fmt in ("PNG", "BMP", "TIFF"):
        widget.combo_format.setCurrentText(fmt)
        assert not widget.chk_save_overlays.isHidden()
        assert widget.lbl_jpeg_quality.isHidden()
        assert widget.jpeg_quality_spin.isHidden()
        assert widget.ply_group.isHidden()

    widget.combo_overwrite.setCurrentText("Overwrite")
    assert tool.params["overwrite_mode"] == "Overwrite"
    widget.combo_results_format.setCurrentText("CSV")
    assert tool.params["results_format"] == "CSV"
    widget.chk_save_results.setChecked(False)
    assert tool.params["save_results"] is False
    assert widget.results_format_widget.isHidden()
    widget.chk_save_results.setChecked(True)
    assert not widget.results_format_widget.isHidden()

    widget.combo_format.setCurrentText("PLY")
    assert tool.params["format"] == "PLY"
    assert "frame_0001.ply" in widget.preview_label.text()
    assert not widget.ply_group.isHidden()
    assert not widget.chk_ply_colors.isHidden()
    assert not widget.ply_points_widget.isHidden()
    assert widget.chk_save_overlays.isHidden()
    assert widget.lbl_jpeg_quality.isHidden()
    widget.ply_points_spin.setValue(5000)
    assert tool.params["ply_target_points"] == 5000
    widget.chk_ply_colors.setChecked(False)
    assert tool.params["ply_colors"] is False

    dialog.close()


def test_writer_config_hides_overlay_and_ply_options_that_do_not_apply(qtbot):
    depth_tool = ImageFileWriter()
    depth_tool.inputs["input image"] = VisionImage(
        np.zeros((8, 8), np.float32)
    )
    dialog, widget = _open_dialog(qtbot, depth_tool)
    assert widget.chk_save_overlays.isHidden()
    assert widget.ply_group.isHidden()
    widget.combo_format.setCurrentText("JPEG")
    assert not widget.lbl_jpeg_quality.isHidden()
    assert widget.chk_save_overlays.isHidden()
    assert widget.ply_group.isHidden()
    widget.combo_format.setCurrentText("FCD")
    assert widget.chk_save_overlays.isHidden()
    assert widget.ply_group.isHidden()
    widget.combo_format.setCurrentText("PLY")
    assert not widget.ply_group.isHidden()
    assert not widget.chk_ply_colors.isHidden()
    assert not widget.ply_points_widget.isHidden()
    dialog.close()

    cloud_tool = ImageFileWriter()
    cloud_tool.inputs["input image"] = VisionImage(
        np.zeros((8, 8, 3), np.uint8)
    )
    cloud_tool.inputs["input image"]._3d_data = {
        "points": np.zeros((1, 3), np.float32)
    }
    dialog, widget = _open_dialog(qtbot, cloud_tool)
    widget.combo_format.setCurrentText("PLY")
    assert not widget.ply_group.isHidden()
    assert not widget.chk_ply_colors.isHidden()
    assert widget.ply_points_widget.isHidden()

    cloud_tool.inputs["input image"]._3d_data = None
    cloud_tool.data_changed.emit()
    qtbot.wait(10)
    assert not widget.ply_points_widget.isHidden()
    dialog.close()


def test_writer_config_shows_last_saved_path(qtbot, tmp_path):
    tool = ImageFileWriter()
    tool.params.update(
        {
            "directory": str(tmp_path),
            "filename_template": "saved",
            "format": "PNG",
            "results_format": "JSON",
        }
    )
    tool.inputs["input image"] = VisionImage(
        np.zeros((6, 8, 3), np.uint8)
    )
    tool.inputs["results"] = ToolResults([ToolResult(id=0)])
    dialog, widget = _open_dialog(qtbot, tool)
    assert widget.label_saved.text() == "Last saved: -"

    tool.run()
    assert tool.last_error is None
    expected = str(tmp_path / "saved.png")
    assert tool.last_saved_path == expected
    tool.data_changed.emit()
    qtbot.wait(10)
    assert widget.label_saved.text() == f"Last saved: {expected}"
    assert widget.label_saved.toolTip() == expected
    dialog.close()
