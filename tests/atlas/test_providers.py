"""What the assistant panel says about the AI apps it drives."""
import sys

import atlas  # noqa: F401
from atlas.agent.providers import Claude


def test_the_default_model_is_named():
    got = Claude._models({"models": [
        {"value": "default", "displayName": "Default (recommended)", "description": "Opus 5.5 · Best for everyday, complex tasks", "supportedEffortLevels": ["low"]},
        {"value": "sonnet", "displayName": "Sonnet 5.5", "description": "Most efficient for simpler tasks"}]})
    assert [(m["id"], m["name"], m["default"]) for m in got] == [("default", "Opus 5.5 (default)", True), ("sonnet", "Sonnet 5.5", False)], got


def test_a_default_that_names_no_model_stays_default():
    assert Claude._models({"models": [{"value": "default", "displayName": "Default", "description": "Use the default model"}]})[0]["name"] == "Default"


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
