"""Color Range configuration: picker and HSV control bindings."""

import numpy as np

import pytest

pytestmark = pytest.mark.ui

from falcocv.core.vision_image import VisionImage
from falcocv.tools.color_range.logic import ColorRange
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog


def test_color_range_picker_updates_wrapped_hsv_bounds(qtbot):
    image = np.zeros((40, 40, 3), np.uint8)
    image[10:30, 10:30] = (0, 0, 255)
    tool = ColorRange()
    tool.inputs["input image"] = VisionImage(image)

    dialog = ToolConfigDialog(tool)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    widget = dialog._config_widget

    widget.btn_pick.setChecked(True)
    assert widget.btn_pick.isEnabled()
    widget._on_viewer_clicked(15, 15)

    assert tool.params["h_min"] == 170
    assert tool.params["h_max"] == 10
    assert tool.params["s_min"] == 195
    assert tool.params["s_max"] == 255
    assert tool.params["v_min"] == 195
    assert tool.params["v_max"] == 255
    assert widget.range_spins["h_min"].value() == 170
    assert widget.range_sliders["h_max"].value() == 10
    assert not widget.btn_pick.isChecked()
    dialog.close()


def test_color_range_controls_stay_in_sync_with_params(qtbot):
    image = np.zeros((30, 30, 3), np.uint8)
    image[:, :] = (0, 255, 0)
    tool = ColorRange()
    tool.inputs["input image"] = VisionImage(image)

    dialog = ToolConfigDialog(tool)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    widget = dialog._config_widget

    widget.range_spins["s_min"].setValue(50)
    assert tool.params["s_min"] == 50
    assert widget.range_sliders["s_min"].value() == 50

    widget.range_sliders["v_max"].setValue(180)
    assert tool.params["v_max"] == 180
    assert widget.range_spins["v_max"].value() == 180

    widget.kernel_spins["blur_kernel"].setValue(4)
    assert tool.params["blur_kernel"] == 5
    assert widget.kernel_spins["blur_kernel"].value() == 5

    widget.combo_shape.setCurrentText("Rectangle")
    assert tool.params["morph_shape"] == "Rectangle"
    widget.chk_invert.setChecked(True)
    assert tool.params["invert"] is True

    widget.record_selector.setCurrentIndex(
        widget.record_selector.findData("binary mask")
    )
    assert not widget.btn_pick.isEnabled()
    assert not widget.roi_editor.isEnabled()
    dialog.close()


def test_color_range_mask_overlay_controls_stay_in_sync(qtbot):
    tool = ColorRange()
    dialog = ToolConfigDialog(tool)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    widget = dialog._config_widget

    assert widget.chk_mask_overlay.isChecked()
    assert tool.params["show_mask_overlay"] is True
    assert widget.mask_alpha_spin.value() == 35
    assert widget.mask_alpha_slider.value() == 35
    assert tool.params["mask_overlay_alpha"] == pytest.approx(0.35)
    assert tool.params["mask_overlay_color"] == [255, 255, 0]

    widget.mask_alpha_spin.setValue(60)
    assert widget.mask_alpha_slider.value() == 60
    assert tool.params["mask_overlay_alpha"] == pytest.approx(0.60)

    widget.mask_alpha_slider.setValue(25)
    assert widget.mask_alpha_spin.value() == 25
    assert tool.params["mask_overlay_alpha"] == pytest.approx(0.25)

    widget.chk_mask_overlay.setChecked(False)
    assert tool.params["show_mask_overlay"] is False

    widget._set_mask_color(12, 34, 56)
    assert tool.params["mask_overlay_color"] == [56, 34, 12]
    assert "rgb(12, 34, 56)" in widget.lbl_mask_color.styleSheet()

    dialog.close()
