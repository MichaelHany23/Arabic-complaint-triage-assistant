"""Headless Streamlit AppTest suite verifying all Nuzul AI console pages render cleanly."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_console_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Triage desk raised exception: {at.exception}"

    at.switch_page("app_pages/shift_command.py")
    at.run()
    assert not at.exception, f"OR shift command center raised exception: {at.exception}"

    at.switch_page("app_pages/benchmark_explorer.py")
    at.run()
    assert not at.exception, f"Benchmark explorer raised exception: {at.exception}"


def test_fast_hotkey_annotator_renders_without_exception() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "tools" / "annotator.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Fast hotkey annotator raised exception: {at.exception}"

