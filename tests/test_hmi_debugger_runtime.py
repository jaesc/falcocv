"""HMI script tracing must not follow the workflow and must keep depth sane."""

import sys
import types

from falcocv.core.hmi import HMIProject
from falcocv.core.script_debugger import TraceDebugger


class _TracingController:
    def __init__(self):
        self.workflow = type("DummyWorkflow", (), {"engine_context": None})()
        self.events = []

    def run(self, advance=True):
        def nested():
            return 1

        nested()


def test_run_slot_suspends_the_script_tracer():
    project = HMIProject()
    slot = project.add_slot(name="Slot1")
    controller = _TracingController()
    slot._controller = controller
    traced_frames = []

    def tracer(frame, event, arg):
        if frame.f_code.co_name in ("run", "nested"):
            traced_frames.append((frame.f_code.co_name, event))
        return tracer

    previous = sys.settrace(tracer)
    try:
        project.run_slot("Slot1")
        assert sys.gettrace() is tracer
    finally:
        sys.settrace(previous)

    assert traced_frames == []


def test_trace_depth_ignores_untraced_frames():
    debugger = TraceDebugger()
    debugger._active = True
    debugger._script_filenames = frozenset(["<script>"])
    debugger._step_mode = "continue"

    def outside_script():
        frame = sys._getframe()
        for _ in range(200):
            debugger._trace_func(frame, "call", None)
        return debugger._depth

    assert outside_script() == 0
    assert debugger._depth == 0


def test_breakpoints_still_pause_after_the_depth_fix():
    debugger = TraceDebugger()
    paused = []
    debugger.set_wait_strategy(lambda event: paused.append(debugger._last_line))
    source = "a = 1\nb = 2\nc = 3\n"
    code = compile(source, "<trace-test>", "exec")
    namespace = {}
    run_fn = types.FunctionType(code, namespace)
    debugger.get_breakpoints = lambda: {2}

    debugger.run_with_debug(
        run_fn, script_filename="<trace-test>", source_text=source
    )

    assert paused == [2]
    assert namespace["b"] == 2


def test_trace_depth_returns_to_zero_after_nested_calls():
    debugger = TraceDebugger()
    paused = []
    debugger.set_wait_strategy(lambda event: paused.append(debugger._last_line))
    source = (
        "def helper(value):\n"
        "    return value + 1\n"
        "\n"
        "result = helper(4)\n"
    )
    code = compile(source, "<trace-nested>", "exec")
    namespace = {}
    run_fn = types.FunctionType(code, namespace)
    debugger.get_breakpoints = lambda: {4}

    debugger.run_with_debug(
        run_fn, script_filename="<trace-nested>", source_text=source
    )

    assert namespace["result"] == 5
    assert paused == [4]
    assert debugger._depth == 0
