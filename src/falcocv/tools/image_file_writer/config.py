import numpy as np
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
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
    FORMAT_EXTENSIONS,
    OVERWRITE_MODES,
    RESULTS_FORMATS,
    ImageFileWriter,
    render_filename_template,
)


class ImageFileWriterConfig(QWidget):
    def __init__(self, tool: ImageFileWriter):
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
            "ImageFileWriter",
        )
        self.main_layout.addWidget(self.content_layout, 1)

        self.footer, self.label_time = create_execution_footer(self)
        self.main_layout.addWidget(self.footer)

        self._update_format_controls()
        self._update_results_controls()
        self._update_ply_controls()
        self._update_preview()
        self.tool.data_changed.connect(self.refresh_ui)
        QTimer.singleShot(100, lambda: self.refresh_ui(auto_fit=True))

    def _build_controls(self):
        output_group = QGroupBox("Output")
        grid = QGridLayout(output_group)

        grid.addWidget(QLabel("Directory:"), 0, 0)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(2)
        self.dir_edit = QLineEdit(str(self.tool.params.get("directory", "")))
        self.dir_edit.setPlaceholderText("Output folder...")
        self.dir_edit.textChanged.connect(self._on_directory_changed)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.clicked.connect(self._on_browse_directory)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(self.btn_browse)
        grid.addLayout(dir_row, 0, 1)

        grid.addWidget(QLabel("Filename:"), 1, 0)
        self.template_edit = QLineEdit(
            str(self.tool.params.get("filename_template", "{tool}_{counter:06d}"))
        )
        self.template_edit.setToolTip(
            "Tokens: {tool}, {name}, {counter}, {timestamp}, {date}, {time}, "
            "{width}, {height}. Do not include the extension."
        )
        self.template_edit.textChanged.connect(self._on_template_changed)
        grid.addWidget(self.template_edit, 1, 1)

        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet("color: #aaa;")
        grid.addWidget(self.preview_label, 2, 0, 1, 2)

        grid.addWidget(QLabel("Format:"), 3, 0)
        self.combo_format = QComboBox()
        self.combo_format.addItems(list(FORMAT_EXTENSIONS.keys()))
        fmt = self.tool.params.get("format", "PNG")
        if self.combo_format.findText(fmt) >= 0:
            self.combo_format.setCurrentText(fmt)
        self.combo_format.currentTextChanged.connect(self._on_format_changed)
        grid.addWidget(self.combo_format, 3, 1)

        self.lbl_jpeg_quality = QLabel("JPEG Quality:")
        grid.addWidget(self.lbl_jpeg_quality, 4, 0)
        self.jpeg_quality_spin = QSpinBox()
        self.jpeg_quality_spin.setRange(1, 100)
        self.jpeg_quality_spin.setValue(
            max(1, min(int(self.tool.params.get("jpeg_quality", 95)), 100))
        )
        self.jpeg_quality_spin.valueChanged.connect(
            lambda value: self._set_int_param("jpeg_quality", value)
        )
        grid.addWidget(self.jpeg_quality_spin, 4, 1)

        grid.addWidget(QLabel("If File Exists:"), 5, 0)
        self.combo_overwrite = QComboBox()
        self.combo_overwrite.addItems(list(OVERWRITE_MODES))
        overwrite = self.tool.params.get("overwrite_mode", "Auto-increment")
        if self.combo_overwrite.findText(overwrite) >= 0:
            self.combo_overwrite.setCurrentText(overwrite)
        self.combo_overwrite.currentTextChanged.connect(
            lambda value: self._set_param("overwrite_mode", value)
        )
        grid.addWidget(self.combo_overwrite, 5, 1)

        self.chk_create_dirs = QCheckBox("Create directories")
        self.chk_create_dirs.setChecked(
            bool(self.tool.params.get("create_directories", True))
        )
        self.chk_create_dirs.toggled.connect(
            lambda value: self._set_param("create_directories", bool(value))
        )
        grid.addWidget(self.chk_create_dirs, 6, 0, 1, 2)
        self.controls_layout.addWidget(output_group)

        extras_group = QGroupBox("Additional Outputs")
        extras_layout = QVBoxLayout(extras_group)
        self.chk_save_overlays = QCheckBox("Save overlays")
        self.chk_save_overlays.setToolTip(
            "Render vector overlays into a copy of the saved image. "
            "FCD and raw depth outputs are never rasterized with overlays."
        )
        self.chk_save_overlays.setChecked(
            bool(self.tool.params.get("save_overlays", False))
        )
        self.chk_save_overlays.toggled.connect(
            lambda value: self._set_param("save_overlays", bool(value))
        )
        extras_layout.addWidget(self.chk_save_overlays)

        self.chk_save_results = QCheckBox("Save results file (JSON/CSV)")
        self.chk_save_results.setToolTip(
            "Write the connected results input as a JSON or CSV file with "
            "the same base name next to the main output "
            "(example: frame.png + frame.json)."
        )
        self.chk_save_results.setChecked(
            bool(self.tool.params.get("save_results", True))
        )
        self.chk_save_results.toggled.connect(self._on_save_results_changed)
        extras_layout.addWidget(self.chk_save_results)

        self.results_format_widget = QWidget()
        results_row = QHBoxLayout(self.results_format_widget)
        results_row.setContentsMargins(0, 0, 0, 0)
        results_row.setSpacing(2)
        self.lbl_results_format = QLabel("Results file format:")
        results_row.addWidget(self.lbl_results_format)
        self.combo_results_format = QComboBox()
        self.combo_results_format.addItems(list(RESULTS_FORMATS))
        results_fmt = self.tool.params.get("results_format", "JSON")
        if self.combo_results_format.findText(results_fmt) >= 0:
            self.combo_results_format.setCurrentText(results_fmt)
        self.combo_results_format.currentTextChanged.connect(
            lambda value: self._set_param("results_format", value)
        )
        results_row.addWidget(self.combo_results_format, 1)
        extras_layout.addWidget(self.results_format_widget)
        self.controls_layout.addWidget(extras_group)

        self.ply_group = QGroupBox("PLY Options")
        ply_layout = QVBoxLayout(self.ply_group)
        self.chk_ply_colors = QCheckBox("Include colors")
        self.chk_ply_colors.setChecked(
            bool(self.tool.params.get("ply_colors", True))
        )
        self.chk_ply_colors.toggled.connect(
            lambda value: self._set_param("ply_colors", bool(value))
        )
        ply_layout.addWidget(self.chk_ply_colors)

        self.ply_points_widget = QWidget()
        ply_row = QHBoxLayout(self.ply_points_widget)
        ply_row.setContentsMargins(0, 0, 0, 0)
        ply_row.setSpacing(2)
        ply_row.addWidget(QLabel("Max points:"))
        self.ply_points_spin = QSpinBox()
        self.ply_points_spin.setRange(0, 100_000_000)
        self.ply_points_spin.setSingleStep(100_000)
        self.ply_points_spin.setValue(
            max(0, int(self.tool.params.get("ply_target_points", 1_000_000)))
        )
        self.ply_points_spin.setToolTip("Target point count; 0 exports every valid pixel.")
        self.ply_points_spin.valueChanged.connect(
            lambda value: self._set_int_param("ply_target_points", value)
        )
        ply_row.addWidget(self.ply_points_spin, 1)
        ply_layout.addWidget(self.ply_points_widget)
        self.controls_layout.addWidget(self.ply_group)

        self.label_saved = QLabel("Last saved: -")
        self.label_saved.setWordWrap(True)
        self.label_saved.setStyleSheet("color: #aaa;")
        self.controls_layout.addWidget(self.label_saved)
        self.controls_layout.addStretch()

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

    def _set_param(self, key, value):
        if self.tool.params.get(key) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _set_int_param(self, key, value):
        value = int(value)
        if int(self.tool.params.get(key, -1)) != value:
            self.tool.params[key] = value
            self.tool.mark_dirty()

    def _on_directory_changed(self, text):
        if self.tool.params.get("directory") != text:
            self.tool.params["directory"] = text
            self.tool.mark_dirty()

    def _on_browse_directory(self):
        start = str(self.tool.params.get("directory", "") or "")
        path = QFileDialog.getExistingDirectory(
            self, "Output Directory", start
        )
        if path:
            self.dir_edit.setText(path)

    def _on_template_changed(self, text):
        if self.tool.params.get("filename_template") != text:
            self.tool.params["filename_template"] = text
            self._update_preview()
            self.tool.mark_dirty()

    def _on_format_changed(self, value):
        self._set_param("format", value)
        self._update_format_controls()
        self._update_preview()

    def _on_save_results_changed(self, checked):
        self._set_param("save_results", bool(checked))
        self._update_results_controls()

    def _input_is_raw_depth(self):
        image = self.tool.inputs.get("input image")
        data = image.data if isinstance(image, VisionImage) else image
        return (
            isinstance(data, np.ndarray)
            and data.ndim == 2
            and data.dtype != np.uint8
        )

    def _input_has_3d_cloud(self):
        image = self.tool.inputs.get("input image")
        return isinstance(image, VisionImage) and getattr(
            image, "_3d_data", None
        ) is not None

    def _update_format_controls(self):
        fmt = self.combo_format.currentText()
        jpeg = fmt == "JPEG"
        self.lbl_jpeg_quality.setVisible(jpeg)
        self.jpeg_quality_spin.setVisible(jpeg)
        self.chk_save_overlays.setVisible(
            fmt in ("PNG", "JPEG", "BMP", "TIFF")
            and not self._input_is_raw_depth()
        )
        self.ply_group.setVisible(fmt == "PLY")
        self._update_ply_controls()

    def _update_results_controls(self):
        self.results_format_widget.setVisible(
            self.chk_save_results.isChecked()
        )

    def _update_ply_controls(self):
        fmt = self.combo_format.currentText()
        if fmt != "PLY":
            return
        self.ply_points_widget.setVisible(not self._input_has_3d_cloud())

    def _update_preview(self):
        fmt = self.combo_format.currentText()
        image = self.tool.inputs.get("input image")
        data = image.data if isinstance(image, VisionImage) else image
        if isinstance(data, np.ndarray) and data.ndim >= 2:
            height, width = data.shape[:2]
        else:
            width, height = 0, 0
        try:
            name = render_filename_template(
                self.template_edit.text(),
                tool_name=self.tool.name,
                counter=1,
                width=width,
                height=height,
            )
            ext = FORMAT_EXTENSIONS.get(fmt, "")
            self.preview_label.setText(f"Preview: {name}{ext}")
        except ValueError as exc:
            self.preview_label.setText(f"Invalid template: {exc}")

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
        saved = getattr(self.tool, "last_saved_path", None)
        self.label_saved.setText(f"Last saved: {saved}" if saved else "Last saved: -")
        self.label_saved.setToolTip(saved or "")
        self._update_format_controls()
        self._update_results_controls()
        self._update_ply_controls()
        self._update_preview()

    def on_record_changed(self):
        self.refresh_ui()

    def on_config_closed(self):
        save_params_splitter(self.content_layout, "ImageFileWriter")
        self.tool.data_changed.disconnect(self.refresh_ui)
