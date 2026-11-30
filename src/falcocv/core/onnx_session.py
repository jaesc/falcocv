"""Process-wide ONNX Runtime session cache.

Creating an ``InferenceSession`` costs ~26-36 ms and ``session.run()`` is
thread-safe for inference, so every consumer of the same model file shares one
session instead of rebuilding it per tool instance.
"""

from __future__ import annotations

import os
import threading

import onnxruntime as ort

_SESSIONS: dict[str, tuple[ort.InferenceSession, str, str]] = {}
_LOCK = threading.Lock()


def get_session(path: str) -> tuple[ort.InferenceSession, str, str]:
    """Return ``(session, input_name, output_name)`` for an ONNX file."""
    key = os.path.abspath(os.fspath(path))
    cached = _SESSIONS.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _SESSIONS.get(key)
        if cached is not None:
            return cached
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 4
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            key, sess_options=options, providers=["CPUExecutionProvider"]
        )
        entry = (
            session,
            session.get_inputs()[0].name,
            session.get_outputs()[0].name,
        )
        _SESSIONS[key] = entry
        return entry


def clear_session_cache() -> None:
    """Drop every cached session (tests and model hot-swap)."""
    with _LOCK:
        _SESSIONS.clear()
