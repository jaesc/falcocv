"""Viewer rendering cache for translucent mask overlays."""

import numpy as np
import pytest

pytestmark = pytest.mark.ui

from falcocv.core.vision_image import VisionImage
from falcocv.ui.widgets.viewer import ImageViewer


def _mask_primitives(viewer):
    return [
        primitive for primitive in viewer._overlay_primitives
        if primitive[0] == "mask_image"
    ]


def test_viewer_builds_mask_overlay_and_reuses_pixmap_on_alpha_change(qtbot):
    viewer = ImageViewer()
    qtbot.addWidget(viewer)
    image = np.zeros((20, 30, 3), np.uint8)
    vision = VisionImage(image)
    layer = vision.get_overlay_layer("default", source_tool="Color Range")
    mask = np.zeros((20, 30), np.uint8)
    mask[5:15, 10:20] = 255
    layer.add_mask(
        mask,
        origin=(0.0, 0.0),
        color=(255, 255, 0),
        fill_alpha=0.4,
        ref_id="mask",
    )

    viewer.set_image(vision)
    primitives = _mask_primitives(viewer)
    assert len(primitives) == 1
    _, pos, pixmap, alpha = primitives[0]
    assert pos.x() == pytest.approx(0.0)
    assert pos.y() == pytest.approx(0.0)
    assert pixmap.width() == 30
    assert pixmap.height() == 20
    assert alpha == pytest.approx(0.4)

    cached_pixmap = pixmap
    layer.elements.clear()
    layer.add_mask(
        mask,
        origin=(0.0, 0.0),
        color=(255, 255, 0),
        fill_alpha=0.75,
        ref_id="mask",
    )
    viewer.set_image(vision)
    primitives = _mask_primitives(viewer)
    assert len(primitives) == 1
    assert primitives[0][2] is cached_pixmap
    assert primitives[0][3] == pytest.approx(0.75)

    viewer.clear()
    assert viewer._mask_pixmap_cache == {}


def test_viewer_downscales_large_mask_pixmap_to_display_resolution(qtbot):
    viewer = ImageViewer()
    qtbot.addWidget(viewer)
    image = np.zeros((4, 5000, 3), np.uint8)
    vision = VisionImage(image)
    layer = vision.get_overlay_layer("default", source_tool="Color Range")
    mask = np.full((4, 5000), 255, np.uint8)
    layer.add_mask(mask, origin=(0.0, 0.0), fill_alpha=0.5)

    viewer.set_image(vision)
    primitives = _mask_primitives(viewer)
    assert len(primitives) == 1
    pixmap = primitives[0][2]
    assert pixmap.width() <= 4096
    assert pixmap.width() >= 4000


def test_viewer_skips_transparent_mask_overlay(qtbot):
    viewer = ImageViewer()
    qtbot.addWidget(viewer)
    vision = VisionImage(np.zeros((10, 10, 3), np.uint8))
    layer = vision.get_overlay_layer("default", source_tool="Color Range")
    layer.add_mask(
        np.full((10, 10), 255, np.uint8),
        origin=(0.0, 0.0),
        fill_alpha=0.0,
    )

    viewer.set_image(vision)
    assert _mask_primitives(viewer) == []
