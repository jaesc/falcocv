"""Batch E: viewer pixmap cache and 3D no-op upload skip."""

import numpy as np
import pytest

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def _qapp():
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_new_vision_image_with_the_same_buffer_reuses_the_pixmap(
    _qapp, monkeypatch
):
    from falcocv.core.vision_image import VisionImage
    from falcocv.ui.widgets import viewer as viewer_module

    calls = []
    original_pixmap = viewer_module.QPixmap

    class CountingPixmap(original_pixmap):
        @staticmethod
        def fromImage(image):
            calls.append(image.size())
            return original_pixmap.fromImage(image)

    monkeypatch.setattr(viewer_module, "QPixmap", CountingPixmap)

    data = np.zeros((48, 64, 3), dtype=np.uint8)
    viewer = viewer_module.ImageViewer()
    viewer.set_image(VisionImage(data))
    assert len(calls) == 1

    # A new VisionImage wrapping the same buffer only adds overlays.
    wrapped = VisionImage(data)
    wrapped.get_overlay_layer("default", source_tool="tool").add_roi(
        [4, 6, 20, 10]
    )
    viewer.set_image(wrapped)

    assert len(calls) == 1
    assert viewer._pixmap_source is data
    assert viewer._overlay_primitives

    # Different display options or a different buffer rebuild the pixmap.
    viewer.set_image(VisionImage(data), depth_display={"colormap": "TURBO"})
    assert len(calls) == 2
    viewer.set_image(VisionImage(data.copy()))
    assert len(calls) == 3


def test_viewer3d_set_data_skips_identical_buffers(_qapp):
    from falcocv.ui.widgets.viewer3d import Viewer3D

    class TestableViewer3D(Viewer3D):
        def __init__(self):
            super().__init__()
            self._gl_initialized = True

        def _build_roi_buffers(self):
            pass

        def _upload_point_data(self):
            self._pending_upload = False

        def update(self, *args, **kwargs):
            pass

        def initializeGL(self):
            pass

    viewer = TestableViewer3D()
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
    )
    colors = np.array([[255, 0, 0]] * 4, dtype=np.uint8)
    viewer.set_data(points, colors)

    viewer.camera.target = np.array([5.0, 6.0, 7.0], dtype=np.float32)
    viewer.camera.distance = 42.0
    calls = []
    viewer._build_lod = lambda: calls.append("lod")
    viewer._upload_point_data = lambda: calls.append("upload")
    viewer._pending_upload = False

    viewer.set_data(points, colors)

    assert calls == []
    assert viewer._pending_upload is False
    assert viewer.camera.distance == 42.0
    assert np.array_equal(viewer.camera.target, [5.0, 6.0, 7.0])

    # A different cloud always uploads and recentres the camera.
    viewer.set_data(points + 1.0, colors)

    assert calls == ["lod"]
    assert viewer._pending_upload is True
    assert viewer.camera.distance != 42.0


def test_viewer3d_set_data_without_colors_skips_when_unchanged(_qapp):
    from falcocv.ui.widgets.viewer3d import Viewer3D

    class TestableViewer3D(Viewer3D):
        def __init__(self):
            super().__init__()
            self._gl_initialized = True

        def _upload_point_data(self):
            self._pending_upload = False

        def update(self, *args, **kwargs):
            pass

        def initializeGL(self):
            pass

    viewer = TestableViewer3D()
    points = np.zeros((3, 3), dtype=np.float32)
    viewer.set_data(points)
    viewer._build_lod = lambda: (_ for _ in ()).throw(
        AssertionError("LOD should not be rebuilt")
    )

    viewer.set_data(points, None)
