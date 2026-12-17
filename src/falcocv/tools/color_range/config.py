import numpy as np
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor

from falcocv.core.vision_image import VisionImage
from falcocv.ui.safe_refresh import safe_refresh
from falcocv.ui.style import disabled_css
from falcocv.ui.tool_config_helpers import (
    add_record_header,
    configure_params_splitter,
    create_execution_footer,
    make_record_selector,
    save_params_splitter,
    wrap_params_scroll,
)
from falcocv.ui.widgets.viewer import ImageViewer

from .logic import (
    DEFAULT_MASK_OVERLAY_ALPHA,
    ColorRange,
    hsv_range_around,
    sample_hsv,
)

_RANGE_KEYS = (
    ("h_min", "H Min", 179),
    ("h_max", "H Max", 179),
    ("s_min", "S Min", 255),
    ("s_max", "S Max", 255),
    ("v_min", "V Min", 255),
    ("v_max", "V Max", 255),
)


class ColorRangeConfig(QWidget):
    def __init__(self, tool: ColorRange):
        super().__init__()
        self.tool = tool

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(5, 5, 5, 5)

        self.content_layout = QSplitter(Qt.Orientation.Horizontal)

        self.left_panel = QWidget()
        self.controls_layout = QVBoxLayout(self.left_panel)
        self.controls_layout.setContentsMargins(0, 0, 0, 0)

        self.right_panel = QWidget()
        self.viewer_layout = QVBoxLayout(self.right_panel)
        self.viewer_layout.setContentsMargins(0, 0, 0, 0)

        self._build_controls()
        self._build_viewer()

        self.left_scroll = wrap_params_scroll(self.left_panel)
        self.content_layout.addWidget(self.left_scroll)
        self.content_layout.addWidget(self.right_panel)

        configure_params_splitter(
            self.content_layout,
            self.left_scroll,
            self.right_panel,
            "ColorRange",
        )
        self.main_layout.addWidget(self.content_layout, 1)

        self.footer, self.label_time = create_execution_footer(self)
        self.main_layout.addWidget(self.footer)

        self.tool.data_changed.connect(self.refresh_ui)
        QTimer.singleShot(100, lambda: self.refresh_ui(auto_fit=True))

    def _build_controls(self):
        from falcocv.ui.widgets.roi_editor import RoiEditorWidget

        self.roi_editor = RoiEditorWidget()
        self.controls_layout.addWidget(self.roi_editor)

        hsv_group = QGroupBox("HSV Range")
        hsv_layout = QVBoxLayout(hsv_group)

        self.btn_pick = QPushButton("Pick Color from Image")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip(
            "Click the input image to sample one pixel and center the HSV "
            "range around it (hue +/-10, saturation/value +/-60)."
        )
        self.btn_pick.toggled.connect(self._on_pick_toggled)
        hsv_layout.addWidget(self.btn_pick)

        self.range_spins = {}
        self.range_sliders = {}
        for key, label, maximum in _RANGE_KEYS:
            row = QHBoxLayout()
            row.setSpacing(4)
            lbl = QLabel(label)
            lbl.setMinimumWidth(42)
            spin = QSpinBox()
            spin.setRange(0, maximum)
            spin.setFixedWidth(54)
            spin.setValue(max(0, min(int(self.tool.params.get(key, 0)), maximum)))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, maximum)
            slider.setValue(spin.value())
            if key.startswith("h"):
                tip = (
                    "OpenCV hue (0-179). H Min > H Max selects the wrap-around "
                    "range across 0/179 (red)."
                )
                spin.setToolTip(tip)
                slider.setToolTip(tip)
            spin.valueChanged.connect(
                lambda value, k=key: self._on_range_changed(k, value)
            )
            slider.valueChanged.connect(
                lambda value, k=key: self._on_range_changed(k, value)
            )
            row.addWidget(lbl)
            row.addWidget(spin)
            row.addWidget(slider, 1)
            hsv_layout.addLayout(row)
            self.range_spins[key] = spin
            self.range_sliders[key] = slider
        self.controls_layout.addWidget(hsv_group)

        prep_group = QGroupBox("Preprocessing")
        prep_grid = QGridLayout(prep_group)
        prep_grid.setSpacing(4)
        self.kernel_spins = {}
        for row_index, (key, label) in enumerate(
            (
                ("blur_kernel", "Blur Kernel:"),
                ("open_kernel", "Open Kernel:"),
                ("close_kernel", "Close Kernel:"),
            )
        ):
            spin = QSpinBox()
            spin.setRange(0, 31)
            spin.setSingleStep(2)
            spin.setValue(max(0, min(int(self.tool.params.get(key, 0)), 31)))
            spin.setToolTip("Kernel size (odd, 0 disables).")
            spin.valueChanged.connect(
                lambda value, k=key, s=spin: self._on_kernel_changed(k, value, s)
            )
            prep_grid.addWidget(QLabel(label), row_index, 0)
            prep_grid.addWidget(spin, row_index, 1)
            self.kernel_spins[key] = spin

        combo_shape_row = 3
        prep_grid.addWidget(QLabel("Kernel Shape:"), combo_shape_row, 0)
        self.combo_shape = QComboBox()
        self.combo_shape.addItems(["Ellipse", "Rectangle", "Cross"])
        shape = self.tool.params.get("morph_shape", "Ellipse")
        if self.combo_shape.findText(shape) >= 0:
            self.combo_shape.setCurrentText(shape)
        self.combo_shape.currentTextChanged.connect(
            lambda value: self._set_param("morph_shape", value)
        )
        prep_grid.addWidget(self.combo_shape, combo_shape_row, 1)

        self.chk_invert = QCheckBox("Invert Mask")
        self.chk_invert.setChecked(bool(self.tool.params.get("invert", False)))
        self.chk_invert.toggled.connect(
            lambda value: self._set_param("invert", bool(value))
        )
        prep_grid.addWidget(self.chk_invert, combo_shape_row + 1, 0, 1, 2)
        self.controls_layout.addWidget(prep_group)

        out_group = QGroupBox("Output")
        out_layout = QVBoxLayout(out_group)
        self.combo_out = QComboBox()
        self.combo_out.addItems(["Full Image", "ROI Only"])
        mode = self.tool.params.get("output_mode", "Full Image")
        if self.combo_out.findText(mode) >= 0:
            self.combo_out.setCurrentText(mode)
        self.combo_out.currentTextChanged.connect(
            lambda value: self._set_param("output_mode", value)
        )
        out_layout.addWidget(QLabel("Output Strategy:"))
        out_layout.addWidget(self.combo_out)
        self.controls_layout.addWidget(out_group)

        mask_group = QGroupBox("Mask Overlay")
        mask_layout = QVBoxLayout(mask_group)
        self.chk_mask_overlay = QCheckBox("Show Mask Overlay")
        self.chk_mask_overlay.setToolTip(
            "Draw the matched mask as a translucent tint over the output image."
        )
        self.chk_mask_overlay.setChecked(
            bool(self.tool.params.get("show_mask_overlay", True))
        )
        self.chk_mask_overlay.toggled.connect(
            lambda value: self._set_param("show_mask_overlay", bool(value))
        )
        mask_layout.addWidget(self.chk_mask_overlay)

        opacity_row = QHBoxLayout()
        opacity_row.setSpacing(4)
        opacity_row.addWidget(QLabel("Opacity:"))
        initial_alpha = self.tool.params.get(
            "mask_overlay_alpha", DEFAULT_MASK_OVERLAY_ALPHA
        )
        try:
            initial_percent = int(round(float(initial_alpha) * 100.0))
        except (TypeError, ValueError):
            initial_percent = int(round(DEFAULT_MASK_OVERLAY_ALPHA * 100.0))
        initial_percent = max(0, min(initial_percent, 100))
        self.mask_alpha_spin = QSpinBox()
        self.mask_alpha_spin.setRange(0, 100)
        self.mask_alpha_spin.setSuffix("%")
        self.mask_alpha_spin.setFixedWidth(62)
        self.mask_alpha_spin.setValue(initial_percent)
        self.mask_alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.mask_alpha_slider.setRange(0, 100)
        self.mask_alpha_slider.setValue(initial_percent)
        self.mask_alpha_spin.valueChanged.connect(
            self._on_mask_alpha_changed
        )
        self.mask_alpha_slider.valueChanged.connect(
            self._on_mask_alpha_changed
        )
        opacity_row.addWidget(self.mask_alpha_spin)
        opacity_row.addWidget(self.mask_alpha_slider, 1)
        mask_layout.addLayout(opacity_row)

        color_row = QHBoxLayout()
        color_row.setSpacing(4)
        self.lbl_mask_color = QLabel()
        self.lbl_mask_color.setFixedSize(22, 22)
        self.btn_mask_color = QPushButton("Choose Color...")
        self.btn_mask_color.setToolTip(
            "Choose the tint color used by the translucent mask overlay."
        )
        self.btn_mask_color.clicked.connect(self._on_choose_mask_color)
        color_row.addWidget(QLabel("Color:"))
        color_row.addWidget(self.lbl_mask_color)
        color_row.addWidget(self.btn_mask_color, 1)
        mask_layout.addLayout(color_row)
        self._update_mask_color_swatch()
        self.controls_layout.addWidget(mask_group)

        vis_group = QGroupBox("Visibility")
        vis_layout = QVBoxLayout(vis_group)
        self.chk_overlays = QCheckBox("Show Overlays")
        self.chk_overlays.setChecked(True)
        self.chk_overlays.toggled.connect(self._on_overlays_toggled)
        vis_layout.addWidget(self.chk_overlays)
        for key, text, default in (
            ("show_search_roi", "Show Search Region", True),
            ("show_bbox", "Show Bounding Box", True),
            ("show_centroid", "Show Centroid", True),
            ("show_labels", "Show Labels", True),
            ("copy_overlays_to_input", "Copy overlays to input image", True),
        ):
            check = QCheckBox(text)
            check.setChecked(bool(self.tool.params.get(key, default)))
            check.toggled.connect(
                lambda value, k=key: self._set_param(k, bool(value))
            )
            vis_layout.addWidget(check)
        self.controls_layout.addWidget(vis_group)

        self.controls_layout.addStretch()

    def _build_viewer(self):
        self.record_selector = make_record_selector()
        self.record_selector.addItem("input image", "input image")
        self.record_selector.addItem("binary mask", "binary mask")
        self.record_selector.addItem("output image", "output image")
        self.record_selector.currentIndexChanged.connect(self.on_record_changed)
        add_record_header(
            self.viewer_layout, self.record_selector, tool=self.tool
        )
        self.viewer = ImageViewer()
        self.roi_editor.set_tool(self.tool, self.viewer)
        self.viewer.mouse_clicked.connect(self._on_viewer_clicked)
        self.viewer_layout.addWidget(self.viewer)

    def _on_range_changed(self, key, value):
        value = int(value)
        spin = self.range_spins[key]
        slider = self.range_sliders[key]
        if spin.value() != value:
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        if slider.value() != value:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        if int(self.tool.params.get(key, -1)) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _on_mask_alpha_changed(self, value):
        value = max(0, min(int(value), 100))
        if self.mask_alpha_spin.value() != value:
            self.mask_alpha_spin.blockSignals(True)
            self.mask_alpha_spin.setValue(value)
            self.mask_alpha_spin.blockSignals(False)
        if self.mask_alpha_slider.value() != value:
            self.mask_alpha_slider.blockSignals(True)
            self.mask_alpha_slider.setValue(value)
            self.mask_alpha_slider.blockSignals(False)
        alpha = value / 100.0
        current = self.tool.params.get(
            "mask_overlay_alpha", DEFAULT_MASK_OVERLAY_ALPHA
        )
        try:
            same = abs(float(current) - alpha) < 1e-9
        except (TypeError, ValueError):
            same = False
        if not same:
            self.tool.params["mask_overlay_alpha"] = alpha
            self.tool.mark_dirty()

    def _mask_color_rgb(self):
        raw = self.tool.params.get("mask_overlay_color", [255, 255, 0])
        try:
            values = [max(0, min(int(v), 255)) for v in list(raw)[:3]]
        except (TypeError, ValueError):
            values = []
        if len(values) < 3:
            return 0, 255, 255
        return values[2], values[1], values[0]

    def _update_mask_color_swatch(self):
        r, g, b = self._mask_color_rgb()
        self.lbl_mask_color.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid #555;"
        )

    def _set_mask_color(self, r, g, b):
        value = [
            max(0, min(int(b), 255)),
            max(0, min(int(g), 255)),
            max(0, min(int(r), 255)),
        ]
        if list(self.tool.params.get("mask_overlay_color", [])) != value:
            self.tool.params["mask_overlay_color"] = value
            self._update_mask_color_swatch()
            self.tool.mark_dirty()

    def _on_choose_mask_color(self):
        r, g, b = self._mask_color_rgb()
        color = QColorDialog.getColor(
            QColor(r, g, b), self, "Mask Overlay Color"
        )
        if color.isValid():
            self._set_mask_color(color.red(), color.green(), color.blue())

    def _on_kernel_changed(self, key, value, spin):
        value = int(value)
        if value != 0:
            if value < 3:
                value = 3
            elif value % 2 == 0:
                value += 1
        if spin.value() != value:
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        if int(self.tool.params.get(key, -1)) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _apply_hsv_range(self, values):
        for key, value in values.items():
            value = int(value)
            self.tool.params[key] = value
            spin = self.range_spins[key]
            slider = self.range_sliders[key]
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self.tool.mark_dirty()

    def _on_pick_toggled(self, checked):
        if not checked:
            return
        if self.record_selector.currentData() != "input image":
            index = self.record_selector.findData("input image")
            if index >= 0:
                self.record_selector.setCurrentIndex(index)
        if self.roi_editor.btn_edit.isChecked():
            self.roi_editor.btn_edit.setChecked(False)

    def _on_viewer_clicked(self, x, y):
        if not self.btn_pick.isChecked():
            return
        if self.record_selector.currentData() != "input image":
            return
        image = self.tool.inputs.get("input image")
        data = image.data if isinstance(image, VisionImage) else image
        if not isinstance(data, np.ndarray) or data.dtype != np.uint8:
            return
        if data.ndim not in (2, 3) or data.size == 0:
            return
        height, width = data.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return
        if data.ndim == 3 and data.shape[2] not in (1, 3, 4):
            return
        try:
            h, s, v = sample_hsv(data, x, y)
        except Exception:
            return
        h_min, h_max, s_min, s_max, v_min, v_max = hsv_range_around(h, s, v)
        self._apply_hsv_range(
            {
                "h_min": h_min,
                "h_max": h_max,
                "s_min": s_min,
                "s_max": s_max,
                "v_min": v_min,
                "v_max": v_max,
            }
        )
        self.btn_pick.setChecked(False)

    @safe_refresh
    def refresh_ui(self, auto_fit=False):
        key = self.record_selector.currentData()
        if not key:
            return
        is_input = key == "input image"
        image = (
            self.tool.inputs.get("input image")
            if is_input
            else self.tool.outputs.get(key)
        )

        if isinstance(image, np.ndarray):
            self.viewer.set_image(image, auto_fit=auto_fit)
            self.viewer.set_roi(None)
        elif isinstance(image, VisionImage):
            self.viewer.set_image(
                image,
                auto_fit=auto_fit,
                render_overlays_flag=self.chk_overlays.isChecked(),
            )
            if is_input:
                roi_data = self.tool.params.get("roi", [0, 0, 0, 0, 0])
                if len(roi_data) >= 4 and roi_data[2] > 0 and roi_data[3] > 0:
                    img_input = self.tool.inputs.get("input image")
                    if isinstance(img_input, VisionImage):
                        abs_roi = img_input.fixture_to_image(roi_data)
                    else:
                        abs_roi = roi_data
                    self.viewer.set_roi(abs_roi)
                else:
                    self.viewer.set_roi(None)
            else:
                self.viewer.set_roi(None)
        else:
            self.viewer.set_image(None)
            self.viewer.set_roi(None)

        self.label_time.setText(f"{self.tool.last_execution_time_ms:.1f} ms")

        disabled = disabled_css()
        self.roi_editor.setEnabled(is_input)
        self.roi_editor.setStyleSheet("" if is_input else disabled)
        if not is_input:
            self.roi_editor.btn_edit.setChecked(False)
            self.viewer.set_roi_editing(False)

        data = image.data if isinstance(image, VisionImage) else image
        can_pick = (
            is_input
            and isinstance(data, np.ndarray)
            and data.dtype == np.uint8
            and data.size > 0
        )
        self.btn_pick.setEnabled(can_pick)
        if not can_pick and self.btn_pick.isChecked():
            self.btn_pick.setChecked(False)

    def on_record_changed(self):
        if self.record_selector.currentData() != "input image":
            self.roi_editor.btn_edit.setChecked(False)
            self.viewer.set_roi_editing(False)
            if self.btn_pick.isChecked():
                self.btn_pick.setChecked(False)
        self.refresh_ui()

    def _on_overlays_toggled(self, value):
        self.refresh_ui()

    def _set_param(self, key, value):
        self.tool.params[key] = value
        self.tool.mark_dirty()

    def on_config_closed(self):
        save_params_splitter(self.content_layout, "ColorRange")
        self.tool.data_changed.disconnect(self.refresh_ui)
