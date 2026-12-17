"""Help dialog: guides, search, tool pages and internal links."""

import pytest
from PyQt6.QtCore import Qt, QUrl

from falcocv.ui.widgets.help_dialog import ToolHelpDialog

pytestmark = pytest.mark.ui


def _dialog(qtbot, key: str = "") -> ToolHelpDialog:
    dialog = ToolHelpDialog(preselected_key=key)
    qtbot.addWidget(dialog)
    return dialog


def _labels(dialog: ToolHelpDialog) -> list[str]:
    labels = []
    for i in range(dialog.list_widget.count()):
        item = dialog.list_widget.item(i)
        key = item.data(Qt.ItemDataRole.UserRole)
        if key:
            labels.append(key)
    return labels


def test_guides_and_tools_are_listed(qtbot):
    dialog = _dialog(qtbot)
    labels = _labels(dialog)

    assert "Getting Started" in labels
    assert "Command Line" in labels
    assert "User Libraries" in labels
    assert "Blob Detector" in labels


def test_guide_renders_sections_without_port_tables(qtbot):
    dialog = _dialog(qtbot, "Getting Started")
    text = dialog.browser.toPlainText()

    assert "Ways to run FalcoCV" in text
    assert "No input ports" not in text


def test_tool_page_keeps_the_port_tables(qtbot):
    dialog = _dialog(qtbot, "Blob Detector")
    text = dialog.browser.toPlainText()

    assert "Inputs" in text
    assert "Outputs" in text


def test_file_writer_help_shows_filename_tokens_and_examples(qtbot):
    dialog = _dialog(qtbot, "Image File Writer")
    text = dialog.browser.toPlainText()

    assert "Filename Tokens" in text
    assert "{timestamp}" in text
    assert "YYYYMMDD_HHMMSS_ffffff" in text
    assert "20261217_143508_123456" in text
    assert "Template Examples" in text
    assert "Image_File_Writer_000001.png" in text


def test_search_filters_the_page_list(qtbot):
    dialog = _dialog(qtbot)

    dialog.search.setText("libraries")

    labels = _labels(dialog)
    assert "User Libraries" in labels
    assert "Blob Detector" not in labels


def test_clearing_the_search_restores_the_list(qtbot):
    dialog = _dialog(qtbot)
    before = dialog.list_widget.count()

    dialog.search.setText("libraries")
    dialog.search.clear()

    assert dialog.list_widget.count() == before


def test_internal_link_selects_the_page(qtbot):
    dialog = _dialog(qtbot)

    dialog._on_anchor(QUrl("page:Command Line"))

    assert dialog._current_key == "Command Line"
    assert "falcocv run" in dialog.browser.toPlainText()


@pytest.mark.parametrize(
    ("needle", "expected"),
    [
        ("gaussian_sigma", "Edge Detection"),
        ("filename_template", "Image File Writer"),
        ("timestamp", "Image File Writer"),
        ("fixture_use_x", "Barcode Decoder"),
    ],
)
def test_search_indexes_parameters_and_tables(qtbot, needle, expected):
    dialog = _dialog(qtbot)

    dialog.search.setText(needle)

    assert expected in _labels(dialog)


def test_transform_and_file_writer_tables_render(qtbot):
    dialog = _dialog(qtbot, "Image Transform")
    text = dialog.browser.toPlainText()
    assert "Transform Modes" in text
    assert "Point References" in text
    assert "Affine" in text
    assert "Perspective" in text

    dialog._on_anchor(QUrl("page:Image File Writer"))
    text = dialog.browser.toPlainText()
    assert "Output Formats" in text
    assert "FCD" in text
    assert "PLY" in text
