import copy

import numpy as np
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt, QTimer

from falcocv.core.vision_image import VisionImage
from falcocv.ui.safe_refresh import safe_refresh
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
    BORDER_MODES,
    INTERPOLATIONS,
    MODE_NAMES,
    OUTPUT_SIZE_NAMES,
    ImageTransform,
    default_affine_pairs,
    default_perspective_pairs,
    enumerate_point_sources,
)


def _make_double_spin(minimum, maximum, decimals=2, step=0.1, suffix=""):
    spin = QDoubleSpinBox()
    spin.setRange(float(minimum), float(maximum))
    spin.setDecimals(int(decimals))
    spin.setSingleStep(float(step))
    if suffix:
        spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    return spin


def _static_point_ref(x=0.0, y=0.0, space="Fixture"):
    return {
        "mode": "Static",
        "x": float(x),
        "y": float(y),
        "space": space,
        "source_tool": "",
        "ref_id": "",
        "type": "POINT",
        "match_index": 0,
    }


class PointRefEditor(QWidget):
    """Editor for one static or dynamic point reference."""

    def __init__(self, ref, on_change):
        super().__init__()
        self._on_change = on_change
        self._ref = copy.deepcopy(ref) if isinstance(ref, dict) else {}
        self._candidates = []
        self._updating = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Static", "Dynamic"])
        layout.addWidget(self.mode_combo)

        self.stack = QStackedWidget()

        static_page = QWidget()
        static_layout = QVBoxLayout(static_page)
        static_layout.setContentsMargins(0, 0, 0, 0)
        static_layout.setSpacing(2)
        xy_row = QHBoxLayout()
        xy_row.setSpacing(2)
        xy_row.addWidget(QLabel("X"))
        self.x_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=0.5)
        self.y_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=0.5)
        xy_row.addWidget(self.x_spin, 1)
        xy_row.addWidget(QLabel("Y"))
        xy_row.addWidget(self.y_spin, 1)
        static_layout.addLayout(xy_row)
        space_row = QHBoxLayout()
        space_row.setSpacing(2)
        space_row.addWidget(QLabel("Space:"))
        self.space_combo = QComboBox()
        self.space_combo.addItems(["Fixture", "Image"])
        space_row.addWidget(self.space_combo, 1)
        static_layout.addLayout(space_row)
        self.stack.addWidget(static_page)

        dynamic_page = QWidget()
        dynamic_layout = QVBoxLayout(dynamic_page)
        dynamic_layout.setContentsMargins(0, 0, 0, 0)
        dynamic_layout.setSpacing(2)
        dynamic_layout.addWidget(QLabel("Source Overlay:"))
        self.source_combo = QComboBox()
        self.source_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.source_combo.setMinimumWidth(160)
        dynamic_layout.addWidget(self.source_combo)
        self.stack.addWidget(dynamic_page)

        layout.addWidget(self.stack)

        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.x_spin.valueChanged.connect(self._on_static_changed)
        self.y_spin.valueChanged.connect(self._on_static_changed)
        self.space_combo.currentTextChanged.connect(self._on_static_changed)
        self.source_combo.currentIndexChanged.connect(self._on_dynamic_changed)

        self.set_from_ref(self._ref)
        self._updating = False

    def set_from_ref(self, ref):
        self._updating = True
        data = copy.deepcopy(ref) if isinstance(ref, dict) else {}
        self._ref = data
        mode = str(data.get("mode", "Static"))
        if mode not in ("Static", "Dynamic"):
            mode = "Dynamic" if mode.lower() == "dynamic" else "Static"
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentText(mode)
        self.mode_combo.blockSignals(False)
        self.stack.setCurrentIndex(1 if mode == "Dynamic" else 0)
        try:
            x = float(data.get("x", 0.0))
        except (TypeError, ValueError):
            x = 0.0
        try:
            y = float(data.get("y", 0.0))
        except (TypeError, ValueError):
            y = 0.0
        self.x_spin.blockSignals(True)
        self.y_spin.blockSignals(True)
        self.x_spin.setValue(x)
        self.y_spin.setValue(y)
        self.x_spin.blockSignals(False)
        self.y_spin.blockSignals(False)
        space = str(data.get("space", "Fixture"))
        if space not in ("Fixture", "Image"):
            space = "Fixture"
        self.space_combo.blockSignals(True)
        self.space_combo.setCurrentText(space)
        self.space_combo.blockSignals(False)
        self.update_candidates(self._candidates)
        self._updating = False

    def _current_dynamic_key(self):
        source_tool = str(self._ref.get("source_tool", "") or "")
        ref_id = str(self._ref.get("ref_id", "") or "")
        type_name = str(self._ref.get("type", "POINT") or "POINT").upper()
        try:
            match_index = int(self._ref.get("match_index", 0) or 0)
        except (TypeError, ValueError):
            match_index = 0
        return source_tool, ref_id, type_name, match_index

    def update_candidates(self, candidates):
        self._candidates = list(candidates or [])
        cur = self._current_dynamic_key()
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        found = -1
        for candidate in self._candidates:
            key = (
                candidate.get("source_tool", ""),
                candidate.get("ref_id", ""),
                str(candidate.get("type", "POINT")).upper(),
                int(candidate.get("match_index", 0)),
            )
            self.source_combo.addItem(
                str(candidate.get("label", key[0])), key
            )
            if key == cur and found < 0:
                found = self.source_combo.count() - 1
        if found < 0 and (cur[0] or cur[1]):
            label = f"{cur[0] or '?'}"
            if cur[1]:
                label += f" / {cur[1]}"
            label += f" ({cur[2]}) (missing)"
            if cur[3]:
                label += f" [#{cur[3] + 1}]"
            self.source_combo.addItem(label, cur)
            found = self.source_combo.count() - 1
        if found >= 0:
            self.source_combo.setCurrentIndex(found)
        elif self.mode_combo.currentText() == "Dynamic" and self.source_combo.count() > 0:
            self.source_combo.setCurrentIndex(0)
        self.source_combo.blockSignals(False)

    def _on_mode_changed(self, mode):
        if self._updating:
            return
        self.stack.setCurrentIndex(1 if mode == "Dynamic" else 0)
        if mode == "Dynamic":
            if self.source_combo.count() > 0:
                cur = self._current_dynamic_key()
                if not (cur[0] or cur[1]):
                    self.source_combo.blockSignals(True)
                    self.source_combo.setCurrentIndex(0)
                    self.source_combo.blockSignals(False)
                    item = self.source_combo.currentData()
                    if isinstance(item, tuple) and len(item) == 4:
                        self._ref.update({
                            "source_tool": item[0],
                            "ref_id": item[1],
                            "type": item[2],
                            "match_index": item[3],
                        })
        self._emit()

    def _on_static_changed(self, *_args):
        if self._updating:
            return
        self._emit()

    def _on_dynamic_changed(self, _index):
        if self._updating:
            return
        item = self.source_combo.currentData()
        if isinstance(item, tuple) and len(item) == 4:
            self._ref.update({
                "source_tool": item[0],
                "ref_id": item[1],
                "type": item[2],
                "match_index": int(item[3]),
            })
        self._emit()

    def _emit(self):
        source_tool, ref_id, type_name, match_index = self._current_dynamic_key()
        ref = {
            "mode": self.mode_combo.currentText(),
            "x": float(self.x_spin.value()),
            "y": float(self.y_spin.value()),
            "space": self.space_combo.currentText(),
            "source_tool": source_tool,
            "ref_id": ref_id,
            "type": type_name,
            "match_index": match_index,
        }
        self._ref = ref
        self._on_change(dict(ref))


class ImageTransformConfig(QWidget):
    def __init__(self, tool: ImageTransform):
        super().__init__()
        self.tool = tool
        self._candidates = []
        self._candidate_signature = None
        self._updating_mode = True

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
            "ImageTransform",
        )
        self.main_layout.addWidget(self.content_layout, 1)

        self.footer, self.label_time = create_execution_footer(self)
        self.main_layout.addWidget(self.footer)

        self.tool.data_changed.connect(self.refresh_ui)
        self._refresh_point_candidates()
        self._updating_mode = False
        QTimer.singleShot(100, lambda: self.refresh_ui(auto_fit=True))

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    def _build_controls(self):
        mode_group = QGroupBox("Transform Mode")
        mode_layout = QVBoxLayout(mode_group)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(list(MODE_NAMES))
        mode = self.tool.params.get("mode", "Rotate")
        if self.combo_mode.findText(mode) >= 0:
            self.combo_mode.setCurrentText(mode)
        self.combo_mode.currentTextChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self.combo_mode)
        self.controls_layout.addWidget(mode_group)

        self.rotate_group = QGroupBox("Rotate")
        r_grid = QGridLayout(self.rotate_group)
        self.angle_spin = _make_double_spin(
            -3600, 3600, decimals=2, step=1.0, suffix="°"
        )
        self.angle_spin.setValue(float(self.tool.params.get("angle", 0.0)))
        self.angle_spin.setToolTip(
            "Positive angles rotate clockwise in image coordinates."
        )
        self.angle_spin.valueChanged.connect(
            lambda value: self._set_float_param("angle", value)
        )
        r_grid.addWidget(QLabel("Angle:"), 0, 0)
        r_grid.addWidget(self.angle_spin, 0, 1)
        r_grid.addWidget(QLabel("Center:"), 1, 0)
        self.combo_center_mode = QComboBox()
        self.combo_center_mode.addItems(["Image Center", "Custom"])
        if self.combo_center_mode.findText(
            self.tool.params.get("center_mode", "Image Center")
        ) >= 0:
            self.combo_center_mode.setCurrentText(
                self.tool.params.get("center_mode", "Image Center")
            )
        self.combo_center_mode.currentTextChanged.connect(
            self._on_center_mode_changed
        )
        r_grid.addWidget(self.combo_center_mode, 1, 1)
        self.lbl_center_x = QLabel("Center X:")
        self.lbl_center_y = QLabel("Center Y:")
        self.center_x_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.center_x_spin.setValue(float(self.tool.params.get("center_x", 0.0)))
        self.center_y_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.center_y_spin.setValue(float(self.tool.params.get("center_y", 0.0)))
        self.center_x_spin.valueChanged.connect(
            lambda value: self._set_float_param("center_x", value)
        )
        self.center_y_spin.valueChanged.connect(
            lambda value: self._set_float_param("center_y", value)
        )
        r_grid.addWidget(self.lbl_center_x, 2, 0)
        r_grid.addWidget(self.center_x_spin, 2, 1)
        r_grid.addWidget(self.lbl_center_y, 3, 0)
        r_grid.addWidget(self.center_y_spin, 3, 1)
        self.controls_layout.addWidget(self.rotate_group)

        self.scale_group = QGroupBox("Scale")
        s_grid = QGridLayout(self.scale_group)
        self.scale_x_spin = _make_double_spin(
            -1000, 1000, decimals=3, step=0.1
        )
        self.scale_x_spin.setValue(float(self.tool.params.get("scale_x", 1.0)))
        self.scale_y_spin = _make_double_spin(
            -1000, 1000, decimals=3, step=0.1
        )
        self.scale_y_spin.setValue(float(self.tool.params.get("scale_y", 1.0)))
        self.scale_x_spin.valueChanged.connect(
            lambda value: self._set_float_param("scale_x", value)
        )
        self.scale_y_spin.valueChanged.connect(
            lambda value: self._set_float_param("scale_y", value)
        )
        s_grid.addWidget(QLabel("Scale X:"), 0, 0)
        s_grid.addWidget(self.scale_x_spin, 0, 1)
        s_grid.addWidget(QLabel("Scale Y:"), 1, 0)
        s_grid.addWidget(self.scale_y_spin, 1, 1)
        s_grid.addWidget(QLabel("Anchor:"), 2, 0)
        self.combo_anchor_mode = QComboBox()
        self.combo_anchor_mode.addItems(["Image Center", "Custom"])
        if self.combo_anchor_mode.findText(
            self.tool.params.get("anchor_mode", "Image Center")
        ) >= 0:
            self.combo_anchor_mode.setCurrentText(
                self.tool.params.get("anchor_mode", "Image Center")
            )
        self.combo_anchor_mode.currentTextChanged.connect(
            self._on_anchor_mode_changed
        )
        s_grid.addWidget(self.combo_anchor_mode, 2, 1)
        self.lbl_anchor_x = QLabel("Anchor X:")
        self.lbl_anchor_y = QLabel("Anchor Y:")
        self.anchor_x_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.anchor_x_spin.setValue(float(self.tool.params.get("anchor_x", 0.0)))
        self.anchor_y_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.anchor_y_spin.setValue(float(self.tool.params.get("anchor_y", 0.0)))
        self.anchor_x_spin.valueChanged.connect(
            lambda value: self._set_float_param("anchor_x", value)
        )
        self.anchor_y_spin.valueChanged.connect(
            lambda value: self._set_float_param("anchor_y", value)
        )
        s_grid.addWidget(self.lbl_anchor_x, 3, 0)
        s_grid.addWidget(self.anchor_x_spin, 3, 1)
        s_grid.addWidget(self.lbl_anchor_y, 4, 0)
        s_grid.addWidget(self.anchor_y_spin, 4, 1)
        self.controls_layout.addWidget(self.scale_group)

        self.translate_group = QGroupBox("Translate")
        t_grid = QGridLayout(self.translate_group)
        self.dx_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.dx_spin.setValue(float(self.tool.params.get("dx", 0.0)))
        self.dy_spin = _make_double_spin(-1e6, 1e6, decimals=2, step=1.0)
        self.dy_spin.setValue(float(self.tool.params.get("dy", 0.0)))
        self.dx_spin.valueChanged.connect(
            lambda value: self._set_float_param("dx", value)
        )
        self.dy_spin.valueChanged.connect(
            lambda value: self._set_float_param("dy", value)
        )
        t_grid.addWidget(QLabel("DX:"), 0, 0)
        t_grid.addWidget(self.dx_spin, 0, 1)
        t_grid.addWidget(QLabel("DY:"), 1, 0)
        t_grid.addWidget(self.dy_spin, 1, 1)
        self.controls_layout.addWidget(self.translate_group)

        self.pairs_group = QGroupBox("Point Pairs")
        pairs_layout = QVBoxLayout(self.pairs_group)
        info = QLabel(
            "Static Fixture points are mapped through the input fixture; "
            "Dynamic points use input overlay image coordinates."
        )
        info.setWordWrap(True)
        pairs_layout.addWidget(info)
        self.btn_use_corners = QPushButton("Use Image Corners")
        self.btn_use_corners.setToolTip(
            "Fill source and destination pairs with the current input image "
            "corners (identity transform in image pixels)."
        )
        self.btn_use_corners.clicked.connect(self._on_use_image_corners)
        pairs_layout.addWidget(self.btn_use_corners)

        affine_defaults = default_affine_pairs()
        perspective_defaults = default_perspective_pairs()
        self._fallback_pairs = {
            "affine_pairs": affine_defaults,
            "perspective_pairs": perspective_defaults,
        }
        self.pair_boxes = []
        self.point_editors = {}
        for index in range(4):
            box = QGroupBox(f"Pair {index + 1}")
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(6, 4, 6, 4)
            box_layout.setSpacing(2)
            origin_label = QLabel("Origin")
            dest_label = QLabel("Destination")
            default_pair = affine_defaults[
                min(index, len(affine_defaults) - 1)
            ]
            origin_editor = PointRefEditor(
                default_pair["source"],
                lambda ref, i=index: self._on_ref_changed(i, "source", ref),
            )
            dest_editor = PointRefEditor(
                default_pair["dest"],
                lambda ref, i=index: self._on_ref_changed(i, "dest", ref),
            )
            self.point_editors[(index, "source")] = origin_editor
            self.point_editors[(index, "dest")] = dest_editor
            box_layout.addWidget(origin_label)
            box_layout.addWidget(origin_editor)
            box_layout.addWidget(dest_label)
            box_layout.addWidget(dest_editor)
            pairs_layout.addWidget(box)
            self.pair_boxes.append(box)
        self.controls_layout.addWidget(self.pairs_group)

        output_group = QGroupBox("Output")
        o_grid = QGridLayout(output_group)
        o_grid.addWidget(QLabel("Output Size:"), 0, 0)
        self.combo_output_size = QComboBox()
        self.combo_output_size.addItems(list(OUTPUT_SIZE_NAMES))
        size = self.tool.params.get("output_size", "Same as Input")
        if self.combo_output_size.findText(size) >= 0:
            self.combo_output_size.setCurrentText(size)
        self.combo_output_size.currentTextChanged.connect(
            self._on_output_size_changed
        )
        o_grid.addWidget(self.combo_output_size, 0, 1)
        self.custom_size_widget = QWidget()
        cs_layout = QHBoxLayout(self.custom_size_widget)
        cs_layout.setContentsMargins(0, 0, 0, 0)
        cs_layout.setSpacing(2)
        self.output_width_spin = QSpinBox()
        self.output_width_spin.setRange(1, 100000)
        self.output_width_spin.setValue(
            max(1, int(self.tool.params.get("output_width", 640)))
        )
        self.output_height_spin = QSpinBox()
        self.output_height_spin.setRange(1, 100000)
        self.output_height_spin.setValue(
            max(1, int(self.tool.params.get("output_height", 480)))
        )
        self.output_width_spin.valueChanged.connect(
            lambda value: self._set_int_param("output_width", value)
        )
        self.output_height_spin.valueChanged.connect(
            lambda value: self._set_int_param("output_height", value)
        )
        cs_layout.addWidget(QLabel("W:"))
        cs_layout.addWidget(self.output_width_spin, 1)
        cs_layout.addWidget(QLabel("H:"))
        cs_layout.addWidget(self.output_height_spin, 1)
        o_grid.addWidget(self.custom_size_widget, 1, 0, 1, 2)
        self.controls_layout.addWidget(output_group)

        resample_group = QGroupBox("Resampling")
        rs_grid = QGridLayout(resample_group)
        rs_grid.addWidget(QLabel("Interpolation:"), 0, 0)
        self.combo_interpolation = QComboBox()
        self.combo_interpolation.addItems(list(INTERPOLATIONS.keys()))
        interpolation = self.tool.params.get("interpolation", "Linear")
        if self.combo_interpolation.findText(interpolation) >= 0:
            self.combo_interpolation.setCurrentText(interpolation)
        self.combo_interpolation.currentTextChanged.connect(
            lambda value: self._set_param("interpolation", value)
        )
        rs_grid.addWidget(self.combo_interpolation, 0, 1)
        rs_grid.addWidget(QLabel("Border Mode:"), 1, 0)
        self.combo_border_mode = QComboBox()
        self.combo_border_mode.addItems(list(BORDER_MODES.keys()))
        border_mode = self.tool.params.get("border_mode", "Constant")
        if self.combo_border_mode.findText(border_mode) >= 0:
            self.combo_border_mode.setCurrentText(border_mode)
        self.combo_border_mode.currentTextChanged.connect(
            self._on_border_mode_changed
        )
        rs_grid.addWidget(self.combo_border_mode, 1, 1)
        rs_grid.addWidget(QLabel("Border Value:"), 2, 0)
        self.border_value_spin = _make_double_spin(
            -65535, 65535, decimals=2, step=1.0
        )
        self.border_value_spin.setValue(
            float(self.tool.params.get("border_value", 0.0))
        )
        self.border_value_spin.valueChanged.connect(
            lambda value: self._set_float_param("border_value", value)
        )
        rs_grid.addWidget(self.border_value_spin, 2, 1)
        self.controls_layout.addWidget(resample_group)

        self.controls_layout.addStretch()

        self._apply_mode_ui(
            self.combo_mode.currentText(), persist=False
        )
        self._update_center_enabled()
        self._update_anchor_enabled()
        self._update_custom_size_visibility()
        self._update_border_value_enabled()

    def _build_viewer(self):
        self.record_selector = make_record_selector()
        self.record_selector.addItem("input image", "input image")
        self.record_selector.addItem("output image", "output image")
        self.record_selector.currentIndexChanged.connect(self.on_record_changed)
        add_record_header(
            self.viewer_layout, self.record_selector, tool=self.tool
        )
        self.viewer = ImageViewer()
        self.viewer_layout.addWidget(self.viewer)

    # ------------------------------------------------------------------
    # Parameter updates
    # ------------------------------------------------------------------
    def _set_param(self, key, value):
        if self.tool.params.get(key) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _set_float_param(self, key, value):
        value = float(value)
        current = self.tool.params.get(key)
        try:
            if current is not None and abs(float(current) - value) < 1e-12:
                return
        except (TypeError, ValueError):
            pass
        self.tool.params[key] = value
        self.tool.mark_dirty()

    def _set_int_param(self, key, value):
        value = int(value)
        if int(self.tool.params.get(key, -1)) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _allowed_output_sizes(self, mode):
        if mode in ("Rotate", "Scale"):
            return list(OUTPUT_SIZE_NAMES)
        return ["Same as Input", "Custom"]

    def _active_pairs_key(self):
        mode = self.combo_mode.currentText()
        if mode == "Affine":
            return "affine_pairs"
        if mode == "Perspective":
            return "perspective_pairs"
        return None

    def _on_mode_changed(self, mode):
        if self._updating_mode:
            return
        self.tool.params["mode"] = mode
        self._apply_mode_ui(mode, persist=True)
        self.tool.mark_dirty()

    def _apply_mode_ui(self, mode, persist=True):
        self.rotate_group.setVisible(mode == "Rotate")
        self.scale_group.setVisible(mode == "Scale")
        self.translate_group.setVisible(mode == "Translate")
        self.pairs_group.setVisible(mode in ("Affine", "Perspective"))
        allowed = self._allowed_output_sizes(mode)
        self.combo_output_size.blockSignals(True)
        model = self.combo_output_size.model()
        for index in range(self.combo_output_size.count()):
            item = model.item(index)
            if item is not None:
                item.setEnabled(
                    self.combo_output_size.itemText(index) in allowed
                )
        if self.combo_output_size.currentText() not in allowed:
            self.combo_output_size.setCurrentText("Same as Input")
            if persist:
                self.tool.params["output_size"] = "Same as Input"
        self.combo_output_size.blockSignals(False)
        if mode in ("Affine", "Perspective"):
            self._load_pairs_from_params()
        self._update_custom_size_visibility()

    def _on_output_size_changed(self, value):
        mode = self.combo_mode.currentText()
        if value not in self._allowed_output_sizes(mode):
            self.combo_output_size.blockSignals(True)
            self.combo_output_size.setCurrentText("Same as Input")
            self.combo_output_size.blockSignals(False)
            value = "Same as Input"
        self._set_param("output_size", value)
        self._update_custom_size_visibility()

    def _update_custom_size_visibility(self):
        self.custom_size_widget.setVisible(
            self.combo_output_size.currentText() == "Custom"
        )

    def _on_center_mode_changed(self, value):
        self._set_param("center_mode", value)
        self._update_center_enabled()

    def _update_center_enabled(self):
        custom = self.combo_center_mode.currentText() == "Custom"
        self.lbl_center_x.setEnabled(custom)
        self.lbl_center_y.setEnabled(custom)
        self.center_x_spin.setEnabled(custom)
        self.center_y_spin.setEnabled(custom)

    def _on_anchor_mode_changed(self, value):
        self._set_param("anchor_mode", value)
        self._update_anchor_enabled()

    def _update_anchor_enabled(self):
        custom = self.combo_anchor_mode.currentText() == "Custom"
        self.lbl_anchor_x.setEnabled(custom)
        self.lbl_anchor_y.setEnabled(custom)
        self.anchor_x_spin.setEnabled(custom)
        self.anchor_y_spin.setEnabled(custom)

    def _on_border_mode_changed(self, value):
        self._set_param("border_mode", value)
        self._update_border_value_enabled()

    def _update_border_value_enabled(self):
        self.border_value_spin.setEnabled(
            self.combo_border_mode.currentText() == "Constant"
        )

    # ------------------------------------------------------------------
    # Point pairs
    # ------------------------------------------------------------------
    def _pairs_list(self, key):
        pairs = self.tool.params.get(key)
        if not isinstance(pairs, list) or not pairs:
            pairs = copy.deepcopy(self._fallback_pairs.get(key, []))
            self.tool.params[key] = pairs
        return pairs

    def _load_pairs_from_params(self):
        key = self._active_pairs_key()
        if key is None:
            return
        pairs = self._pairs_list(key)
        count = 3 if key == "affine_pairs" else 4
        for index in range(4):
            box = self.pair_boxes[index]
            box.setVisible(index < count)
            if index >= count:
                continue
            pair = pairs[index] if index < len(pairs) else {}
            if not isinstance(pair, dict):
                pair = {}
            default_pair = self._fallback_pairs[key][index]
            source = pair.get("source") or default_pair["source"]
            dest = pair.get("dest") or default_pair["dest"]
            origin_editor = self.point_editors[(index, "source")]
            dest_editor = self.point_editors[(index, "dest")]
            origin_editor.set_from_ref(source)
            dest_editor.set_from_ref(dest)
            origin_editor.update_candidates(self._candidates)
            dest_editor.update_candidates(self._candidates)

    def _on_ref_changed(self, index, side, ref):
        key = self._active_pairs_key()
        if key is None:
            return
        pairs = copy.deepcopy(self._pairs_list(key))
        defaults = self._fallback_pairs[key]
        while len(pairs) < len(defaults):
            pairs.append(copy.deepcopy(defaults[len(pairs)]))
        while len(pairs) <= index:
            pairs.append(copy.deepcopy(defaults[-1]))
        pair = pairs[index] if isinstance(pairs[index], dict) else {}
        pair = dict(pair)
        pair[side] = dict(ref)
        pairs[index] = pair
        self.tool.params[key] = pairs
        self.tool.mark_dirty()

    def _on_use_image_corners(self):
        img = self.tool.inputs.get("input image")
        data = img.data if isinstance(img, VisionImage) else img
        if not isinstance(data, np.ndarray) or data.ndim < 2:
            return
        h, w = data.shape[:2]
        key = self._active_pairs_key()
        if key == "affine_pairs":
            corners = [(0.0, 0.0), (float(w - 1), 0.0), (0.0, float(h - 1))]
        elif key == "perspective_pairs":
            corners = [
                (0.0, 0.0),
                (float(w - 1), 0.0),
                (float(w - 1), float(h - 1)),
                (0.0, float(h - 1)),
            ]
        else:
            return
        pairs = [
            {
                "source": _static_point_ref(x, y, "Image"),
                "dest": _static_point_ref(x, y, "Image"),
            }
            for x, y in corners
        ]
        self.tool.params[key] = pairs
        self._load_pairs_from_params()
        self.tool.mark_dirty()

    def _refresh_point_candidates(self):
        img = self.tool.inputs.get("input image")
        candidates = (
            enumerate_point_sources(img) if isinstance(img, VisionImage) else []
        )
        signature = tuple(
            (
                item["source_tool"],
                item["ref_id"],
                item["type"],
                item["match_index"],
                round(float(item["point"][0]), 6),
                round(float(item["point"][1]), 6),
            )
            for item in candidates
        )
        if signature == self._candidate_signature:
            return
        self._candidate_signature = signature
        self._candidates = candidates
        for editor in self.point_editors.values():
            editor.update_candidates(candidates)

    # ------------------------------------------------------------------
    # Viewer / lifecycle
    # ------------------------------------------------------------------
    @safe_refresh
    def refresh_ui(self, auto_fit=False):
        key = self.record_selector.currentData()
        if not key:
            return
        is_input = key == "input image"
        image = (
            self.tool.inputs.get("input image")
            if is_input
            else self.tool.outputs.get("output image")
        )
        if isinstance(image, np.ndarray):
            self.viewer.set_image(image, auto_fit=auto_fit)
        elif isinstance(image, VisionImage):
            self.viewer.set_image(
                image, auto_fit=auto_fit, render_overlays_flag=True
            )
        else:
            self.viewer.set_image(None)
        self.label_time.setText(f"{self.tool.last_execution_time_ms:.1f} ms")
        self._refresh_point_candidates()

    def on_record_changed(self):
        self.refresh_ui()

    def on_config_closed(self):
        save_params_splitter(self.content_layout, "ImageTransform")
        self.tool.data_changed.disconnect(self.refresh_ui)
