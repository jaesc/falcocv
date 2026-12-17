"""Image Transform configuration: modes, point pairs and dynamic sources."""

import numpy as np
import pytest

pytestmark = pytest.mark.ui

from falcocv.core.vision_image import VisionImage
from falcocv.tools.image_transform.logic import ImageTransform
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog


def _open_dialog(qtbot, tool):
    dialog = ToolConfigDialog(tool)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    return dialog, dialog._config_widget


def test_mode_and_output_controls_update_params(qtbot):
    tool = ImageTransform()
    dialog, widget = _open_dialog(qtbot, tool)

    assert widget.record_selector.count() == 2
    assert widget.record_selector.itemData(0) == "input image"
    assert widget.record_selector.itemData(1) == "output image"
    assert not widget.rotate_group.isHidden()
    assert widget.scale_group.isHidden()
    assert widget.pairs_group.isHidden()

    widget.combo_mode.setCurrentText("Scale")
    assert tool.params["mode"] == "Scale"
    assert not widget.scale_group.isHidden()
    assert widget.rotate_group.isHidden()

    widget.combo_mode.setCurrentText("Translate")
    assert tool.params["mode"] == "Translate"
    assert not widget.translate_group.isHidden()
    model = widget.combo_output_size.model()
    auto_index = widget.combo_output_size.findText("Auto Bounding Box")
    assert not model.item(auto_index).isEnabled()
    widget.combo_output_size.setCurrentIndex(auto_index)
    assert widget.combo_output_size.currentText() == "Same as Input"
    assert tool.params["output_size"] == "Same as Input"

    widget.combo_output_size.setCurrentText("Custom")
    assert tool.params["output_size"] == "Custom"
    assert not widget.custom_size_widget.isHidden()
    widget.output_width_spin.setValue(320)
    widget.output_height_spin.setValue(200)
    assert tool.params["output_width"] == 320
    assert tool.params["output_height"] == 200

    widget.combo_interpolation.setCurrentText("Cubic")
    assert tool.params["interpolation"] == "Cubic"
    widget.combo_border_mode.setCurrentText("Replicate")
    assert tool.params["border_mode"] == "Replicate"
    assert not widget.border_value_spin.isEnabled()
    widget.combo_border_mode.setCurrentText("Constant")
    assert widget.border_value_spin.isEnabled()
    widget.border_value_spin.setValue(12.5)
    assert tool.params["border_value"] == pytest.approx(12.5)
    dialog.close()


def test_point_pair_editors_static_dynamic_and_missing_candidates(qtbot):
    image = np.zeros((30, 40, 3), np.uint8)
    vision = VisionImage(image)
    tool = ImageTransform()
    tool.inputs["input image"] = vision
    dialog, widget = _open_dialog(qtbot, tool)

    widget.combo_mode.setCurrentText("Affine")
    assert not widget.pairs_group.isHidden()
    assert not widget.pair_boxes[0].isHidden()
    assert not widget.pair_boxes[2].isHidden()
    assert widget.pair_boxes[3].isHidden()

    origin = widget.point_editors[(0, "source")]
    assert origin.source_combo.count() == 0

    layer = vision.get_overlay_layer("default", source_tool="Blob Detector")
    layer.add_point((5.0, 7.0), ref_id="blob_0")
    tool.data_changed.emit()
    qtbot.wait(10)
    assert origin.source_combo.count() == 1
    assert "blob_0" in origin.source_combo.itemText(0)

    origin.mode_combo.setCurrentText("Dynamic")
    origin.source_combo.setCurrentIndex(0)
    source_ref = tool.params["affine_pairs"][0]["source"]
    assert source_ref["mode"] == "Dynamic"
    assert source_ref["source_tool"] == "Blob Detector"
    assert source_ref["ref_id"] == "blob_0"
    assert source_ref["type"] == "POINT"

    dest = widget.point_editors[(0, "dest")]
    dest.x_spin.setValue(12.5)
    dest.y_spin.setValue(34.25)
    dest.space_combo.setCurrentText("Image")
    dest_ref = tool.params["affine_pairs"][0]["dest"]
    assert dest_ref["mode"] == "Static"
    assert dest_ref["x"] == pytest.approx(12.5)
    assert dest_ref["y"] == pytest.approx(34.25)
    assert dest_ref["space"] == "Image"

    widget.combo_mode.setCurrentText("Perspective")
    assert not widget.pair_boxes[3].isHidden()
    widget.btn_use_corners.click()
    pairs = tool.params["perspective_pairs"]
    assert len(pairs) == 4
    corners = [(0.0, 0.0), (39.0, 0.0), (39.0, 29.0), (0.0, 29.0)]
    for pair, (x, y) in zip(pairs, corners):
        for side in ("source", "dest"):
            ref = pair[side]
            assert ref["mode"] == "Static"
            assert ref["space"] == "Image"
            assert (ref["x"], ref["y"]) == pytest.approx((x, y))

    widget.combo_mode.setCurrentText("Affine")
    widget.btn_use_corners.click()
    pairs = tool.params["affine_pairs"]
    assert len(pairs) == 3
    assert np.allclose(
        [(pair["source"]["x"], pair["source"]["y"]) for pair in pairs],
        [(0.0, 0.0), (39.0, 0.0), (0.0, 29.0)],
    )
    dialog.close()
