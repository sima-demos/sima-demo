from importlib.metadata import version

import sima_demo
import sima_demo_board  # noqa: F401  (the board package imports)


def test_versions_match():
    assert sima_demo.__version__ == version("sima-demo")
