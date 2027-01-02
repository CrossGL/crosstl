"""Fixtures for the coverage worker tests."""

from contextlib import closing

import pytest


@pytest.fixture(scope="module")
def _browser_pages():
    from tests.coverage.webgl_worker import BrowserPages

    with closing(BrowserPages()) as pages:
        yield pages


@pytest.fixture
def isolated_webgl(monkeypatch, _browser_pages):
    from tools.coverage import webgl

    monkeypatch.setattr(webgl, "_run_browser", _browser_pages)
