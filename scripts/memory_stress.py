"""Measure FalcoCV memory across workflow runs and job replacements.

This is a manual stress harness, not a unit test.  It loads a job, runs it,
opens and closes every tool configuration and replaces the workflow with a
fresh copy, reporting the process RSS after each cycle.  A healthy run
plateaus; a leak keeps growing by roughly one frame per cycle.

Usage:
    python scripts/memory_stress.py --job path/to/job.cvj --cycles 5
    python scripts/memory_stress.py --job path/to/job.cvj --cycles 5 --no-configs
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault(
    "FALCOCV_CONFIG_DIR",
    tempfile.mkdtemp(prefix="falcocv-memory-stress-"),
)

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "cpp" / "bin"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import psutil  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from falcocv.core.job_manager import JobManager  # noqa: E402
from falcocv.core.workflow import Workflow  # noqa: E402
from falcocv.ui.widgets.tool_config_dialog import ToolConfigDialog  # noqa: E402
from falcocv.ui.widgets.workflow_editor import WorkflowEditor  # noqa: E402


def _load_workflow(path: Path) -> Workflow:
    workflow = Workflow()
    JobManager().load_job(workflow, str(path))
    return workflow


def _rss_mb(process) -> float:
    return process.memory_info().rss / 1e6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Path to the .cvj job")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument(
        "--timeout", type=float, default=600.0,
        help="Seconds to wait for one workflow run",
    )
    parser.add_argument(
        "--no-configs", action="store_true",
        help="Do not open/close the tool configuration windows",
    )
    args = parser.parse_args(argv)

    job = Path(args.job).expanduser().resolve()
    if not job.is_file():
        parser.error(f"job not found: {job}")

    app = QApplication.instance() or QApplication([])
    process = psutil.Process(os.getpid())
    baseline = _rss_mb(process)
    print(f"[memory] baseline {baseline:.1f} MB")

    editor = WorkflowEditor(_load_workflow(job))
    editor.show()
    app.processEvents()
    print(f"[memory] editor + job {_rss_mb(process):.1f} MB")

    samples = []
    for cycle in range(max(1, int(args.cycles))):
        started = time.time()
        if not editor.engine.run_workflow(False):
            print("[memory] engine is busy; aborting", file=sys.stderr)
            return 2
        if not editor.engine.wait_idle(int(args.timeout * 1000)):
            print(
                "[memory] workflow did not finish before the timeout",
                file=sys.stderr,
            )
            return 2
        app.processEvents()

        if not args.no_configs:
            for tool in list(editor.workflow.iter_tools_recursive()):
                dialog = ToolConfigDialog(tool)
                dialog.show()
                app.processEvents()
                dialog.close()
                app.processEvents()

        # Replace the workflow exactly like File > Open does.  The old
        # workflow, its tool outputs and the viewer buffers must be released.
        editor.set_workflow(_load_workflow(job))
        app.processEvents()
        gc.collect()
        app.processEvents()

        sample = _rss_mb(process)
        samples.append(sample)
        elapsed = time.time() - started
        print(
            f"[memory] cycle {cycle + 1}: {sample:.1f} MB "
            f"(+{sample - baseline:.1f} MB, {elapsed:.1f} s)"
        )

    if len(samples) >= 3:
        growth = samples[-1] - samples[1]
        print(f"[memory] growth after warm-up: {growth:+.1f} MB")
        if growth > 256.0:
            print(
                "[memory] WARNING: RSS keeps growing; check for retained "
                "workflows, viewers or tool caches.",
                file=sys.stderr,
            )

    editor.shutdown()
    editor.deleteLater()
    app.processEvents()
    print(f"[memory] final {_rss_mb(process):.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
