"""Stress the 3D viewers while tool configs and workflows are replaced.

Reproduces the production sequence around a workflow finish and a job/config
change: a visible Viewer3D holds a cloud, the camera is moving, and the tool
configuration (or the whole workflow) is closed and rebuilt.

    gdb --args .venv313/bin/python scripts/stress_config_3d.py --cycles 200
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "cpp" / "bin"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from falcocv.core.vision_image import VisionImage  # noqa: E402
from falcocv.tools.height_blobs.logic import HeightBlobs3D  # noqa: E402
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog  # noqa: E402
from falcocv.ui.widgets.viewer3d import Viewer3D  # noqa: E402


def _cloud(seed: int, count: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-400.0, 400.0, count).astype(np.float32)
    y = rng.uniform(-300.0, 300.0, count).astype(np.float32)
    z = (np.sin(x / 35.0) * 20.0).astype(np.float32)
    points = np.column_stack((x, y, z))
    colors = rng.integers(50, 250, (count, 3), dtype=np.uint8)
    return points, colors


def _make_image(seed: int, count: int) -> VisionImage:
    points, colors = _cloud(seed, count)
    image = VisionImage(np.zeros((64, 64), dtype=np.float32))
    image._3d_data = {
        "points": points,
        "colors": colors,
        "bbox_center": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "bbox_size": np.array([800.0, 600.0, 40.0], dtype=np.float32),
    }
    # Production outputs carry world-space overlays (blob centroids, contours
    # and measurement lines); they exercise Viewer3D._set_overlays, which
    # uploads to the GL context outside paintGL.
    layer = image.get_overlay_layer("default")
    layer.add_world_points(points[:: max(1, count // 500)], color=(255, 255, 0))
    layer.add_world_line(
        (-400.0, -300.0, 0.0), (400.0, 300.0, 0.0), color=(255, 50, 50)
    )
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--points", type=int, default=1_000_000)
    parser.add_argument("--life", type=float, default=0.7)
    args = parser.parse_args(argv)

    faulthandler.enable(all_threads=True)
    app = QApplication.instance() or QApplication([])

    state = {"viewer": None, "ticks": 0}

    def move_camera():
        viewer = state["viewer"]
        if viewer is None:
            return
        try:
            state["ticks"] += 1
            viewer.camera.azimuth = (viewer.camera.azimuth + 2.0) % 360.0
            viewer.camera.elevation = max(
                -89.0, min(89.0, viewer.camera.elevation + 0.5)
            )
            viewer.camera.distance = max(1.0, viewer.camera.distance * 1.005)
            viewer._lod_focus_timer.start(150)
            viewer.update()
        except RuntimeError:
            state["viewer"] = None
        except Exception:
            traceback.print_exc()

    timer = QTimer()
    timer.setInterval(16)
    timer.timeout.connect(move_camera)
    timer.start()

    for cycle in range(1, args.cycles + 1):
        tool = HeightBlobs3D()
        tool.inputs["input image"] = _make_image(cycle, args.points)
        dialog = ToolConfigDialog(tool)
        dialog.resize(1200, 850)
        dialog.show()
        app.processEvents()

        config = dialog._config_widget
        viewer = getattr(config, "viewer3d", None)
        if viewer is None:
            print("[stress-cfg] Viewer3D unavailable", flush=True)
            return 2
        config.chk_show3d.setChecked(True)
        app.processEvents()
        state["viewer"] = viewer
        viewer.setFocus()

        deadline = time.monotonic() + args.life
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)

        # Close while the viewer is active and a paint may be queued.
        state["viewer"] = None
        dialog.close()
        app.processEvents()
        del config, viewer, tool, dialog
        gc.collect()
        app.processEvents()

        if cycle % 10 == 0:
            print(
                f"[stress-cfg] cycle {cycle} ticks={state['ticks']}",
                flush=True,
            )

    timer.stop()
    print("[stress-cfg] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
