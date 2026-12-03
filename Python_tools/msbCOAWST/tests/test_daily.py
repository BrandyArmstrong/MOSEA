"""Synthetic date and input-template regression tests."""

from datetime import date

import pytest

from msbcoawst.daily import DailyRun, render_template, write_new_input


def test_year_boundary():
    run = DailyRun(date(2025, 12, 31))
    assert run.end == date(2026, 1, 1)
    assert run.filenames()["DAILY_RIVER_FILE"] == "river_force_20251231_20260101.nc"


def test_leap_day():
    assert DailyRun(date(2024, 2, 29)).end == date(2024, 3, 1)


def test_render_and_prevent_overwrite(tmp_path):
    run = DailyRun(date(2026, 12, 2))
    template = tmp_path / "template.in"
    output = tmp_path / "rendered.in"
    template.write_text(" ".join(run.filenames()))
    write_new_input(template, output, run)
    assert output.read_text() == " ".join(run.filenames().values())
    with pytest.raises(FileExistsError):
        write_new_input(template, output, run)


def test_missing_placeholder():
    with pytest.raises(ValueError, match="Missing template token"):
        render_template("invalid", DailyRun(date(2026, 12, 2)))