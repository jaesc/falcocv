"""Process-wide ONNX session cache (batch D)."""

import os

import pytest

from falcocv.core import onnx_session
from falcocv.core.models import models_dir


def _model(name):
    path = models_dir() / name
    if not path.exists():
        pytest.skip(f"{name} is not available locally")
    return str(path)


@pytest.fixture(autouse=True)
def _clear_cache():
    onnx_session.clear_session_cache()
    yield
    onnx_session.clear_session_cache()


def test_same_path_returns_the_same_session():
    path = _model("EfficientNet-B0.onnx")

    first = onnx_session.get_session(path)
    second = onnx_session.get_session(path)

    assert first[0] is second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]


def test_relative_and_absolute_paths_share_the_entry(monkeypatch, tmp_path):
    path = _model("EfficientNet-B0.onnx")
    session = onnx_session.get_session(path)[0]
    relative = os.path.relpath(path, os.getcwd())

    assert onnx_session.get_session(relative)[0] is session


def test_preload_warms_the_cache_for_the_engine():
    path = _model("EfficientNet-B0.onnx")
    from falcocv.core.classifier.inference import (
        ClassifierInferenceEngine,
        preload_classifier_model,
    )

    assert preload_classifier_model() is True
    cached = onnx_session.get_session(path)[0]
    engine = ClassifierInferenceEngine()
    engine._ensure_model()

    assert engine._session is cached


def test_anomaly_backbones_share_one_session():
    path = _model("EfficientNet-B0-MultiLayer.onnx")
    from falcocv.core.anomaly.backbone_effnet import EfficientNetBackbone

    first = EfficientNetBackbone()
    second = EfficientNetBackbone()
    first._ensure_model()
    second._ensure_model()

    assert first._session is second._session
    assert first._session is onnx_session.get_session(path)[0]
