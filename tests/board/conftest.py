import sys

import pytest
from helpers import FAKE_PYNEAT, FakeInsight, start

sys.path.insert(0, str(FAKE_PYNEAT))  # the GenAI worker's tests import the fake pyneat


@pytest.fixture
def insight():
    server = FakeInsight()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def page_dir(tmp_path):
    page = tmp_path / "browser"
    page.mkdir()
    (page / "index.html").write_text("<html>index</html>")
    (page / "main.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("outside the page")
    return page


@pytest.fixture
def served(page_dir, insight):
    server, url = start(page_dir, f"http://127.0.0.1:{insight.server_address[1]}")
    yield url
    server.stop()
