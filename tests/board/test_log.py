import re
import subprocess
import time

import pytest
from helpers import STAMP

from sima_demo_board.log import DATE_FORMAT, log, stamp


@pytest.fixture
def berlin(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_stamp_is_the_local_time_to_the_second_with_its_offset(berlin):
    assert stamp(1798449303.9) == "2026-12-28T10:15:03+01:00"
    assert stamp(1782634503) == "2026-06-28T10:15:03+02:00"  # summer time
    assert re.fullmatch(STAMP, stamp())


def test_log_prints_a_line_after_its_time(capsys):
    before = time.time()
    log("loaded m in 2.5 s")
    line = capsys.readouterr().out
    match = re.fullmatch(rf"({STAMP}) loaded m in 2\.5 s\n", line)
    assert match, line
    assert stamp(int(before)) <= match[1] <= stamp(time.time())  # the time it was written


def test_date_format_is_stamps_for_gnu_date(berlin):
    """Lines a shell writes (a long board command's header) take their time from GNU date."""
    for when in (1798449303, 1782634503):
        shown = subprocess.run(
            ["date", "-d", f"@{when}", DATE_FORMAT], capture_output=True, text=True, check=True
        )
        assert shown.stdout.strip() == stamp(when)
