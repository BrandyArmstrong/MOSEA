# msbCOAWST Python conversion — draft, 2026-12-03.
# Workflow source: input_phase_MSBROMS.m and change_force_names.plx.
# Original workflow attributed to Brandy Armstrong, USM (draft repository header).
# Converted with AGENT_A guidance; attribution and licensing require human review.
# msbCOAWST often uses Generative AI (GenAI) for code development and refactoring.
# Whenever GenAI is used, msbCOAWST requires a full human review of code before
# it is added to its repositories.
"""Plan Daily ROMS filenames and render input without external side effects.

This module does not generate forcing, submit HPC jobs, or replace cron.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


@dataclass(frozen=True)
class DailyRun:
    """One previous-day ROMS simulation interval.

    Parameters
    ----------
    start : datetime.date
        First modeled calendar day, in the established workflow convention.
    """

    start: date

    @property
    def end(self) -> date:
        """Day immediately after ``start`` (exclusive interval endpoint)."""
        return self.start + timedelta(days=1)

    def filenames(self) -> dict[str, str]:
        """Build the filenames substituted into the legacy ROMS template."""
        start = self.start.strftime("%Y%m%d")
        end = self.end.strftime("%Y%m%d")
        return {
            "DAILY_ATM_FILE": f"BigGrid_Atm_{start}_HRRRop.nc",
            "DAILY_RIVER_FILE": f"river_force_{start}_{end}.nc",
            "DAILY_BRY_FILE": f"msbROMS_bc_{start}_AMSEAS.nc",
        }


def render_template(template: str, run: DailyRun) -> str:
    """Replace the three required filename placeholders in a ROMS input file.

    Parameters
    ----------
    template : str
        Text of the existing ``ocean_concorde.in`` template.
    run : DailyRun
        Simulation dates from which forcing filenames are derived.

    Returns
    -------
    str
        ROMS input text containing the three resolved filenames.

    Raises
    ------
    ValueError
        If any required placeholder is absent from the template.
    """
    for placeholder, filename in run.filenames().items():
        if placeholder not in template:
            raise ValueError(f"Missing template token: {placeholder}")
        template = template.replace(placeholder, filename)
    return template


def write_new_input(template_path: Path, output_path: Path, run: DailyRun) -> None:
    """Render a new ROMS input file without overwriting an existing file.

    The temporary file is written alongside the destination to make the
    hard-link operation atomic on its local filesystem. The existing file is
    never replaced, including when two processes target the same name.
    """
    rendered = render_template(template_path.read_text(encoding="utf-8"), run)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, delete=False
    ) as output:
        temporary_path = Path(output.name)
        output.write(rendered)
    try:
        os.link(temporary_path, output_path)
    finally:
        temporary_path.unlink()


def main() -> None:
    """Print a non-operational plan; optionally render a new local input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start", type=date.fromisoformat,
        default=date.today() - timedelta(days=1),
        help="First simulation day (YYYY-MM-DD); defaults to yesterday locally.",
    )
    parser.add_argument("--template", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if (arguments.template is None) != (arguments.output is None):
        parser.error("--template and --output must be supplied together")

    run = DailyRun(arguments.start)
    print(json.dumps({
        "start": run.start.isoformat(),
        "end": run.end.isoformat(),
        "files": run.filenames(),
        "production_enabled": False,
    }, indent=2))
    if arguments.template is not None:
        write_new_input(arguments.template, arguments.output, run)


if __name__ == "__main__":
    main()