"""Workflow/service/viewer lifetimes must not retain full-resolution frames."""

import gc
import threading
import time
import weakref

import numpy as np
import pytest

from falcocv.core.tool_base import BaseTool
from falcocv.core.vision_image import VisionImage
from falcocv.core.workflow import Workflow
from falcocv.core.workflow_controller import WorkflowController
from falcocv.ui import execution_service
from falcocv.ui.execution_service import ExecutionService
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog
from falcocv.ui.widgets.viewer import ImageViewer
from falcocv.ui.widgets.viewer3d import Viewer3D
from falcocv.ui.widgets.workflow_editor import WorkflowEditor

pytestmark = pytest.mark.ui


class _SlowTool(BaseTool):
    """A tool that keeps the worker busy until the test releases it."""

    def __init__(self):
        super().__init__("Slow")
        self.params = {}
        self.inputs = {}
        self.outputs = {"output image": None}
        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, advance=False):
        self.outputs["output image"] = VisionImage(
            np.ones((128, 128, 3), dtype=np.uint8)
        )
        self.started.set()
        self.release.wait(5.0)


def test_orphaned_service_releases_the_workflow(qtbot):
    workflow = Workflow()
    workflow.stop_on_error = False
    tool = _SlowTool()
    workflow.add_tool(tool)
    controller = WorkflowController(workflow)
    controller.set_scheduler(lambda callback: callback())
    service = ExecutionService(controller)
    try:
        assert service.run_workflow(False) is True
        assert tool.started.wait(2.0)
        assert service.shutdown(timeout_ms=1) is False

        # The orphan must not keep a second reference to the workflow.
        assert service.controller is None

        tool.release.set()
        qtbot.waitUntil(
            lambda: not service._thread.isRunning(), timeout=5000
        )
        qtbot.wait(50)
        workflow_ref = weakref.ref(workflow)
        tool_ref = weakref.ref(tool)
        del workflow, controller, tool, service
        gc.collect()
        qtbot.wait(50)
        assert workflow_ref() is None
        assert tool_ref() is None
    finally:
        execution_service._ORPHANED_SERVICES.clear()


def test_set_workflow_releases_the_old_workflow(qtbot):
    old = Workflow()
    tool = _SlowTool()
    tool.release.set()
    old.add_tool(tool)
    # A real output array: the viewer and the tool both reference it.
    tool.outputs["output image"] = VisionImage(
        np.ones((256, 256, 3), dtype=np.uint8)
    )
    old_ref = weakref.ref(old)

    editor = WorkflowEditor(old)
    qtbot.addWidget(editor)
    editor.show()
    qtbot.wait(10)
    editor.set_workflow(Workflow())
    qtbot.wait(50)
    del old, tool
    gc.collect()
    qtbot.wait(50)

    assert old_ref() is None
    editor.shutdown()
    editor.deleteLater()


def _make_tool_with_image():
    from falcocv.tools.height_blobs.logic import HeightBlobs3D

    tool = HeightBlobs3D()
    image = VisionImage(np.ones((96, 128, 3), dtype=np.uint8))
    tool.inputs["input image"] = image
    return tool, image


def test_tool_config_close_clears_its_viewer(qtbot):
    tool, image = _make_tool_with_image()
    dialog = ToolConfigDialog(tool)
    dialog.show()
    qtbot.wait(10)
    viewer = dialog._config_widget.viewer
    viewer.set_image(image)
    assert viewer._current_raw_image is image.data

    dialog.close()
    assert viewer._current_raw_image is None
    assert viewer._pixmap_source is None
    assert viewer._current_vision_image is None
    assert tool._config_window is None


def test_image_viewer_clear_releases_the_frame(qtbot):
    data = np.ones((64, 64, 3), dtype=np.uint8)
    image = VisionImage(data)
    viewer = ImageViewer()
    qtbot.addWidget(viewer)
    viewer.set_image(image)
    assert viewer._current_raw_image is data

    viewer.clear()
    assert viewer._current_raw_image is None
    assert viewer._pixmap_source is None
    assert viewer._current_vision_image is None
    assert viewer._overlay_primitives == []

    data_ref = weakref.ref(data)
    del data, image
    gc.collect()
    assert data_ref() is None


def test_viewer3d_clear_releases_the_cloud(qtbot):
    points = np.zeros((32, 3), dtype=np.float32)
    colors = np.zeros((32, 3), dtype=np.uint8)
    viewer = Viewer3D()
    qtbot.addWidget(viewer)
    viewer.set_data(points, colors)
    assert len(viewer._points) == 32

    viewer.clear()
    assert viewer._points.size == 0
    assert viewer._colors.size == 0
    assert viewer._data_points_ref is None
    assert viewer._lod_count == 0

    points_ref = weakref.ref(points)
    del points, colors
    gc.collect()
    assert points_ref() is None
