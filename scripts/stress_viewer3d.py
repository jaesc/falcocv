"""Drive a 3D point-cloud viewer like an operator while runs finish.

This is a manual stress harness, not a unit test.  It creates a Viewer3D,
uploads clouds repeatedly (as a workflow finish does), and moves the camera
between uploads.  Run it under gdb to catch a native crash:

    gdb --args .venv313/bin/python scripts/stress_viewer3d.py --seconds 120

A healthy run prints one line per second and exits with code 0.
"""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "cpp" / "bin"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QPointF, QTimer, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from falcocv.ui.widgets.viewer3d import Viewer3D  # noqa: E402


def _cloud(seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-500.0, 500.0, count).astype(np.float32)
    y = rng.uniform(-500.0, 500.0, count).astype(np.float32)
    z = (np.sin(x / 40.0) * 20.0 + np.cos(y / 30.0) * 15.0).astype(np.float32)
    points = np.column_stack((x, y, z))
    colors = rng.integers(40, 255, (count, 3), dtype=np.uint8)
    return points, colors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--points", type=int, default=1_500_000)
    parser.add_argument("--upload-every", type=float, default=1.0)
    args = parser.parse_args(argv)

    faulthandler.enable(all_threads=True)
    app = QApplication.instance() or QApplication([])

    viewer = Viewer3D()
    viewer.resize(1400, 1000)
    viewer.show()
    viewer.raise_()
    app.processEvents()

    points, colors = _cloud(0, args.points)
    viewer.set_data(points, colors)
    app.processEvents()
    print(f"[stress3d] first cloud {len(points)} points", flush=True)

    started = time.monotonic()
    last_report = started
    last_upload = started
    seed = 1
    ticks = 0
    drag_x = 0
    drag_y = 0
    pressed = False

    def tick_body():
        nonlocal last_report, last_upload, seed, ticks, drag_x, drag_y, pressed
        now = time.monotonic()
        if now - started > args.seconds:
            timer.stop()
            print("[stress3d] done", flush=True)
            app.quit()
            return

        # Finish a synthetic run now and then: new buffers, camera reset and
        # overlay/ROI refresh, exactly like WorkflowEditor.update_viewer_image.
        if now - last_upload >= args.upload_every:
            seed += 1
            pts, cols = _cloud(seed, args.points)
            viewer.set_data(pts, cols)
            viewer.set_roi(np.array([0.0, 0.0, 0.0]), np.array([900.0, 900.0, 50.0]))
            viewer.show_roi(True)
            last_upload = now

        # Continuous orbit/pan/wheel, like a mouse drag.
        ticks += 1
        if ticks % 2 == 0:
            drag_x += 3
            drag_y += 1
            pos = QPointF(viewer.rect().center())
            global_pos = QPointF(viewer.mapToGlobal(pos.toPoint()))
            if pressed:
                event = QMouseEvent(
                    QMouseEvent.Type.MouseMove,
                    pos,
                    global_pos,
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                viewer.mouseMoveEvent(event)
            else:
                press = QMouseEvent(
                    QMouseEvent.Type.MouseButtonPress,
                    pos,
                    global_pos,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                viewer.mousePressEvent(press)
                pressed = True
        else:
            viewer.camera.elevation = max(
                -89.0, min(89.0, viewer.camera.elevation + 0.75)
            )
            viewer.camera.distance = max(1.0, viewer.camera.distance * 1.01)
            viewer._lod_focus_timer.start(150)
            viewer.update()

        if now - last_report >= 1.0:
            print(
                f"[stress3d] t={now - started:.0f}s ticks={ticks} "
                f"clouds={seed} points={viewer._point_count}",
                flush=True,
            )
            last_report = now

    def tick():
        try:
            tick_body()
        except Exception:
            # An exception escaping a Qt slot aborts the process; report it
            # and keep the harness alive so a real crash stays visible.
            traceback.print_exc()

    timer = QTimer()
    timer.setInterval(16)
    timer.timeout.connect(tick)
    timer.start()

    code = app.exec()
    viewer.clear()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
