"""Replay the production tux_pins session while moving the 3D cameras.

Loads the real job in a MainWindow, runs the workflow in a loop, opens the
Block configurations (each with a nested editor and 3D viewer), selects 3D
records and moves the cameras continuously.  Run it under gdb to catch the
native crash reported while moving a point-cloud camera:

    gdb --args .venv313/bin/python scripts/stress_tux_pins.py --seconds 600

This is a manual stress harness, not a unit test.
"""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "cpp" / "bin"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import psutil  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from falcocv.core.config import ConfigManager  # noqa: E402
from falcocv.core.job_manager import JobManager  # noqa: E402
from falcocv.core.vision_image import VisionImage  # noqa: E402
from falcocv.core.workflow import Workflow  # noqa: E402
from falcocv.core.workflow_controller import ControllerState  # noqa: E402
from falcocv.tools.block.logic import Block  # noqa: E402
from falcocv.ui.tool_signal_dispatcher import install_tool_signal_dispatcher  # noqa: E402
from falcocv.ui.widgets.job_config_dialog import JobConfigDialog  # noqa: E402
from falcocv.ui.widgets.tool_config_dialog import open_tool_config  # noqa: E402
from falcocv.ui.widgets.toolbox import Toolbox  # noqa: E402
from falcocv.ui.widgets.workflow_editor import WorkflowEditor  # noqa: E402

JOB = Path(
    os.environ.get("FALCOCV_STRESS_JOB", "/home/medios/shared/tux_pins.cvj")
)
RUN_DIR = Path(tempfile.mkdtemp(prefix="falcocv-tux-stress-"))


def _is_3d(editor) -> bool:
    return (
        getattr(editor, "viewer_3d", None) is not None
        and getattr(editor, "viewer", None) is editor.viewer_3d
        and editor.viewer_stack.currentWidget() is editor.viewer_3d
    )


def _select_3d_record(editor) -> bool:
    """Select the first record that carries a non-empty point cloud."""
    try:
        if _is_3d(editor):
            return True
        count = editor.record_selector.count()
    except RuntimeError:
        return False
    for index in range(count):
        text = editor.record_selector.itemText(index)
        if not text:
            continue
        try:
            data, _tool = editor.find_record_by_path(editor.workflow, text)
        except Exception:
            continue
        if not isinstance(data, VisionImage):
            continue
        cloud = getattr(data, "_3d_data", None)
        if not cloud:
            continue
        points = cloud.get("points")
        if points is None or len(points) == 0:
            continue
        if editor.record_selector.currentIndex() != index:
            editor.record_selector.setCurrentIndex(index)
        try:
            editor.chk_show3d.setChecked(True)
            editor.update_viewer_image()
        except Exception:
            traceback.print_exc()
        return True
    return False


def _move_camera(viewer, state) -> None:
    if viewer is None or not viewer.isVisible():
        return
    state["ticks"] += 1
    try:
        viewer.camera.azimuth = (viewer.camera.azimuth + 1.7) % 360.0
        viewer.camera.elevation = max(
            -85.0, min(85.0, viewer.camera.elevation + 0.35)
        )
        viewer.camera.distance = max(1.0, viewer.camera.distance * 1.004)
        viewer._lod_focus_timer.start(150)
        viewer.update()
    except RuntimeError:
        pass
    except Exception:
        traceback.print_exc()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", default=str(JOB))
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument(
        "--keep-configs",
        type=int,
        default=1,
        help="Block configuration windows kept open at the same time.",
    )
    parser.add_argument(
        "--config-life",
        type=float,
        default=8.0,
        help="Seconds a Block configuration stays open before it is cycled.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2,
        help="Override connectors_master_samples to shorten a run.",
    )
    args = parser.parse_args(argv)

    faulthandler.enable(all_threads=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(RUN_DIR)

    app = QApplication.instance() or QApplication([])
    install_tool_signal_dispatcher()

    import falcocv.main as falco_main
    from falcocv.main import MainWindow

    # MainWindow resolves these names from the module globals that main()
    # normally installs after the splash screen.
    falco_main.ConfigManager = ConfigManager
    falco_main.Workflow = Workflow
    falco_main.ControllerState = ControllerState
    falco_main.JobManager = JobManager
    falco_main.WorkflowEditor = WorkflowEditor
    falco_main.Toolbox = Toolbox
    falco_main.JobConfigDialog = JobConfigDialog

    window = MainWindow()
    window.show()
    window.open_job_from_path(str(Path(args.job)))
    app.processEvents()
    if not window.workflow.tools:
        print("[stress-tux] job did not load", flush=True)
        return 2
    window.workflow.engine_context = {
        "connectors_master_samples": args.samples
    }

    process = psutil.Process(os.getpid())
    started = time.monotonic()
    state = {
        "ticks": 0,
        "record_switches": 0,
        "configs_opened": 0,
        "runs_finished": 0,
        "last_busy": False,
        "dialogs": [],
        "next_config": 3.0,
        "next_record": 2.0,
        "next_status": 10.0,
    }

    def camera_tick():
        try:
            _move_camera(getattr(window.editor, "viewer_3d", None), state)
            dialogs = state["dialogs"]
            if dialogs:
                # Round-robin through the open config windows; moving every
                # nested camera on every tick is needlessly heavy.
                state["camera_index"] = (
                    state.get("camera_index", 0) + 1
                ) % len(dialogs)
                entry = dialogs[state["camera_index"]]
                block_config = getattr(entry["dialog"], "_config_widget", None)
                nested = getattr(block_config, "editor", None)
                _move_camera(getattr(nested, "viewer_3d", None), state)
        except Exception:
            traceback.print_exc()

    def tick():
        try:
            now = time.monotonic()
            elapsed = now - started
            if elapsed > args.seconds:
                timer.stop()
                print("[stress-tux] done", flush=True)
                app.quit()
                return

            engine = window.editor.engine
            busy = bool(engine.is_busy) if engine is not None else False
            if state["last_busy"] and not busy:
                state["runs_finished"] += 1
                print(
                    f"[stress-tux] run finished #{state['runs_finished']} "
                    f"at t={elapsed:.0f}s",
                    flush=True,
                )
            state["last_busy"] = busy

            # Keep a 3D record selected in the main editor.
            if now >= state["next_record"]:
                state["next_record"] = now + 5.0
                if _select_3d_record(window.editor):
                    state["record_switches"] += 1

            # Keep several Block configurations open at once, as in the
            # production session, and cycle the oldest one.
            dialogs = state["dialogs"]
            if (
                len(dialogs) < max(1, args.keep_configs)
                and now >= state["next_config"]
            ):
                blocks = [
                    tool
                    for tool in window.workflow.tools
                    if isinstance(tool, Block)
                ]
                if blocks:
                    block = blocks[state["configs_opened"] % len(blocks)]
                    try:
                        dialog = open_tool_config(block, parent=window)
                        dialogs.append(
                            {
                                "dialog": dialog,
                                "block": block,
                                "since": now,
                                "selected": False,
                            }
                        )
                        state["configs_opened"] += 1
                        state["next_config"] = now + 2.0
                        print(
                            f"[stress-tux] opened {block.name} "
                            f"({state['configs_opened']}, "
                            f"{len(dialogs)} open)",
                            flush=True,
                        )
                    except Exception:
                        traceback.print_exc()
                        state["next_config"] = now + 5.0

            for entry in list(dialogs):
                nested = getattr(
                    entry["dialog"]._config_widget, "editor", None
                )
                if (
                    nested is not None
                    and not entry["selected"]
                    and now - entry["since"] >= 1.0
                ):
                    entry["selected"] = True
                    try:
                        _select_3d_record(nested)
                    except Exception:
                        traceback.print_exc()

            if dialogs:
                oldest = min(dialogs, key=lambda item: item["since"])
                if now - oldest["since"] >= args.config_life:
                    try:
                        oldest["dialog"].close()
                    except RuntimeError:
                        pass
                    dialogs.remove(oldest)
                    state["next_config"] = now + 1.0
                    print(
                        f"[stress-tux] closed {oldest['block'].name} "
                        f"({len(dialogs)} open)",
                        flush=True,
                    )

            if now >= state["next_status"]:
                state["next_status"] = now + 15.0
                rss = process.memory_info().rss / 1e6
                print(
                    f"[stress-tux] t={elapsed:.0f}s busy={busy} "
                    f"runs={state['runs_finished']} "
                    f"configs={state['configs_opened']} "
                    f"ticks={state['ticks']} rss={rss:.0f}MB",
                    flush=True,
                )
        except Exception:
            traceback.print_exc()

    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(tick)
    timer.start()

    camera = QTimer()
    camera.setInterval(16)
    camera.timeout.connect(camera_tick)
    camera.start()

    window.editor.engine.start_loop()
    print(
        f"[stress-tux] loaded {len(window.workflow.tools)} tools; "
        f"loop started (samples={args.samples})",
        flush=True,
    )

    code = app.exec()
    camera.stop()
    try:
        for entry in list(state["dialogs"]):
            try:
                entry["dialog"].close()
            except RuntimeError:
                pass
        window.close()
    except Exception:
        traceback.print_exc()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
