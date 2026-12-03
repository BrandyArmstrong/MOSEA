# msbCOAWST — Daily Python conversion (development draft)

This project is a **non-operational starter implementation** for replacing a MATLAB/Python Daily input workflow with a documented Python workflow. Existing MATLAB, cron, downloads, Magnolia jobs, and production NetCDF files are **not** modified. The next priorities are local-NetCDF validation, HRRR atmospheric forcing, river forcing, and AMSEAS boundary conversion; Daily_3Day follows afterward.

The project standardizes on `Concorde_d4r_exp_kdpass2_BC_shipfix.nc`. It uses **local filesystem data access only**; no THREDDS dependency is planned. Data and machine-specific settings are intentionally excluded from this public repository. The example config is not yet connected to the CLI.

## First commands on Yacumama

From the repository root (after cloning it and switching to this branch):

```bash
cd Python_tools/msbCOAWST
python -m pip install -e '.[test]'
python -m pytest -q
python -m msbcoawst.daily --start 2026-12-02
```

Optionally produce a **new** local ROMS input file, without overwriting an existing one:

```bash
python -m msbcoawst.daily --start 2026-12-02 \
  --template /path/to/ocean_concorde.in \
  --output /path/to/new_ocean_msbCOAWST.in
```

Expected filenames: `BigGrid_Atm_20261202_HRRRop.nc`, `river_force_20261202_20261203.nc`, and `msbROMS_bc_20261202_AMSEAS.nc`.

## Review status and provenance

Source: `input_phase_MSBROMS.m` (Daily workflow) and `change_force_names.plx`. Original workflow attributed to Brandy Armstrong, University of Southern Mississippi. This draft was converted following AGENT_A (Aldgisl) guidance. Draft copyright wording in `Code/Repository_copyright_header` is subject to review; no software license has been inferred.

**No scientific numerical parity has been established.** The tests cover only calendar arithmetic, filename generation and template rendering. This code must not be added to cron or deployed in production.

msbCOAWST often uses Generative AI (GenAI) for code development and refactoring. Whenever GenAI is used, msbCOAWST requires a full human review of code before it is added to its repositories.