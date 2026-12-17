"""Application help pages: structure, links and coverage."""

import re

from falcocv.ui.app_help import APP_HELP
from falcocv.ui.tool_help import TOOL_HELP, TYPE_TO_HELP_KEY

#: Persisted internal/state blobs that are intentionally not user parameters.
INTERNAL_TOOL_PARAMS = {
    "TemplateMatch": {"train_image_b64", "template_b64", "is_trained"},
    "ShapeMatch": {
        "model_b64",
        "train_image_b64",
        "train_image_token",
        "train_mask_b64",
        "is_trained",
        "template_size",
        "train_fixture",
    },
    "Classifier": {
        "is_trained",
        "class_data",
        "class_labels",
        "projection_b64",
        "memory_bank_data",
        "thresholds",
    },
    "AnomalyDetector": {"is_trained"},
}

GUIDE_CATEGORIES = {"Getting Started", "Guides", "Reference"}


def test_guides_are_merged_into_tool_help():
    for key in APP_HELP:
        assert TOOL_HELP[key] is APP_HELP[key]


def test_every_guide_has_the_required_structure():
    for key, entry in APP_HELP.items():
        assert entry["kind"] == "guide", key
        assert entry["name"] == key, key
        assert entry["category"] in GUIDE_CATEGORIES, key
        assert entry["purpose"].strip(), key
        assert entry["sections"], key
        for section in entry["sections"]:
            assert section.get("title", "").strip(), key
            assert section.get("html", "").strip(), key


def test_guide_names_are_unique():
    assert len(APP_HELP) == len({entry["name"] for entry in APP_HELP.values()})


def test_see_also_targets_resolve():
    for key, entry in APP_HELP.items():
        for target in entry.get("see_also", []):
            assert target in TOOL_HELP, f"{key} -> {target}"


def test_guides_cover_the_main_user_topics():
    expected = {
        "Getting Started",
        "Your First Workflow",
        "Files, Folders & Logs",
        "Troubleshooting",
        "Vision Editor",
        "Running Jobs",
        "HMI Designer",
        "Web Dashboard & HMI",
        "Communications",
        "Custom Tools & Debugger",
        "3D & Depth",
        "User Libraries",
        "Command Line",
    }
    assert expected <= set(APP_HELP)


def test_every_registered_tool_has_a_help_page():
    import falcocv.tools  # noqa: F401
    from falcocv.core.tool_registry import get_all_tools

    for reg in get_all_tools():
        key = TYPE_TO_HELP_KEY.get(reg.tool_type, reg.default_name)
        assert key in TOOL_HELP, (
            f"{reg.tool_type} (default name {reg.default_name!r}) has no help page"
        )


def test_tool_help_covers_current_user_params_and_group():
    import falcocv.tools  # noqa: F401
    from falcocv.core.tool_registry import get_all_tools

    for reg in get_all_tools():
        key = TYPE_TO_HELP_KEY.get(reg.tool_type, reg.default_name)
        entry = TOOL_HELP[key]
        assert entry.get("category") == reg.group, key
        tool = reg.cls()
        actual = set(tool.params)
        names = " ".join(p.get("name", "") for p in entry.get("params", []))
        tokens = set(
            re.findall(
                r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*",
                names,
            )
        )
        stale = sorted(
            token for token in tokens if token.split(".")[0] not in actual
        )
        assert not stale, f"{key}: stale or unknown documented params: {stale}"
        documented = {token.split(".")[0] for token in tokens}
        missing = sorted(
            actual - documented - INTERNAL_TOOL_PARAMS.get(reg.tool_type, set())
        )
        assert not missing, f"{key}: undocumented params: {missing}"
