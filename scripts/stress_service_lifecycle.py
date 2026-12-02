"""Hammer the orphaned ExecutionService lifecycle.

A workflow that blocks longer than the shutdown timeout is orphaned; its
QThread finishes later while the GUI event loop keeps running.  This exercises
the hand-off between ``_ORPHANED_SERVICES``, ``QThread.finished`` and the
Python wrapper destruction:

    gdb --args .venv313/bin/python scripts/stress_service_lifecycle.py --cycles 300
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
from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

from falcocv.core.tool_base import BaseTool  # noqa: E402
from falcocv.core.vision_image import VisionImage  # noqa: E402
from falcocv.core.workflow import Workflow  # noqa: E402
from falcocv.core.workflow_controller import WorkflowController  # noqa: E402
from falcocv.ui import execution_service  # noqa: E402
from falcocv.ui.execution_service import ExecutionService  # noqa: E402


class BlockingTool(BaseTool):
    def __init__(self):
        super().__init__("Blocking")
        self.params = {}
        self.inputs = {}
        self.outputs = {"output image": None}
        import threading

        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, advance=False):
        self.outputs["output image"] = VisionImage(
            np.ones((16, 16, 3), dtype=np.uint8)
        )
        self.started.set()
        self.release.wait(2.0)


def _spin(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args(argv)

    faulthandler.enable(all_threads=True)
    app = QApplication.instance() or QApplication([])

    # A visible-ish widget that repaints continuously, like the 3D viewer.
    widget = QWidget()
    widget.resize(400, 300)
    widget.show()
    state = {"ticks": 0, "errors": 0}

    def paint_tick():
        try:
            state["ticks"] += 1
            widget.update()
        except Exception:
            traceback.print_exc()

    timer = QTimer()
    timer.setInterval(16)
    timer.timeout.connect(paint_tick)
    timer.start()

    for cycle in range(1, args.cycles + 1):
        workflow = Workflow()
        workflow.stop_on_error = False
        tool = BlockingTool()
        workflow.add_tool(tool)
        controller = WorkflowController(workflow)
        controller.set_scheduler(lambda callback: callback())
        service = ExecutionService(controller)
        if not service.run_workflow(False):
            print("[stress-svc] run_workflow refused", flush=True)
            return 2
        if not tool.started.wait(2.0):
            print("[stress-svc] tool did not start", flush=True)
            return 2

        # Force the orphan path without blocking the GUI for five seconds.
        if service.shutdown(timeout_ms=1):
            print("[stress-svc] shutdown stopped unexpectedly", flush=True)
            return 2
        assert service.controller is None
        tool.release.set()

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            app.processEvents()
            if not service._thread.isRunning():
                break
            time.sleep(0.005)
        # One more turn lets the queued finished signal and the retired
        # service release run.
        _spin(app, 0.05)
        if service in execution_service._ORPHANED_SERVICES:
            print("[stress-svc] orphan was not retired", flush=True)
            return 2
        if service in execution_service._RETIRED_SERVICES:
            print("[stress-svc] retired service was not released", flush=True)
            return 2

        del tool, controller, workflow, service
        gc.collect()
        app.processEvents()

        if cycle % 25 == 0:
            print(
                f"[stress-svc] cycle {cycle} ticks={state['ticks']}",
                flush=True,
            )

    timer.stop()
    widget.close()
    print("[stress-svc] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
