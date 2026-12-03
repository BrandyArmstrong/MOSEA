# Daily conversion status (2026-12-03)

| Original source | Python status |
| --- | --- |
| `input_phase_MSBROMS.m` | Daily calendar and filename planning only |
| `change_force_names.plx` | Literal ROMS input-template substitution implemented |
| `rap2roms_new_Yacumama_msbROMS_pylocal.m` | Not converted; hourly HRRR physics pending |
| `msbROMS_nwm_river_forcing_daily_podaacsst_med_range.m` | Not converted; NWM discharge and SST processing pending |
| `Parallel_AMSEAS_Processing_yacumama_daily_nomads.m` | Not converted; boundary interpolation pending |
| HRRR Python downloaders | Source review and reuse pending |
| Local NetCDF scientific comparison | Not yet implemented |
| Cron / Magnolia submission | Not implemented; existing production unchanged |
| Daily_3Day | Deferred to phase two |

## Scientific safeguards

- Use **only** `Concorde_d4r_exp_kdpass2_BC_shipfix.nc` in the new implementation.
- Retain large NetCDF and operational source data on the local filesystem.
- Compare Python outputs against MATLAB outputs using identical input datasets.
- Keep production cron, existing MATLAB code, and Magnolia submission unchanged until human review and validated parity.
- Preserve original source attribution, physical units, masks, grid staggering, sigma depths and temporal conventions in future modules.
- Never use code in this branch as an operational replacement without scientific validation.

## Sources and attribution

Derived from the MATLAB Daily workflow and Perl template utility supplied by the original workflow author. Attribution uses the draft `Repository_copyright_header` in the shared source folder. The final copyright text and license are pending human review.

msbCOAWST often uses Generative AI (GenAI) for code development and refactoring. Whenever GenAI is used, msbCOAWST requires a full human review of code before it is added to its repositories.