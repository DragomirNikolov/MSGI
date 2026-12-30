# Colocated bulk observations

`bulk_data_colocated.nc` contains all 7,543 input rows, 25 vertical bins and
two bounds per bin. Original dataframe indices and row order are preserved.
The file uses NetCDF4 (HDF5) format and CF-1.10 conventions.

Regenerate from any working directory:

```sh
/opt/miniconda3/envs/gte_env/bin/python /Volumes/University_stuff/Code_Projects/MSGI/publication_data/bulk_data_netcdf.py
```

The exporter accepts `--input PATH` and `--output PATH`. It requires numpy,
pandas, pyarrow, netCDF4 and xarray; the existing `gte_env` supplies them.
Existing output files are overwritten.

## Scientific conventions

- History samples use `rel_ind + Glac_peak_ind`.
- `rel_time(idx)` is a shared coordinate for glaciation-centered analysis,
  measured in minutes with zero at glaciation peak. Absolute `time(idx)`
  remains available to identify observations. Both appear in measurement
  variables' CF `coordinates` attributes; neither changes the `idx` dimension.
- `pavi_IF` is whole-cloud `ice_frac_hist` at that timestep.
- `dardar_IF` is `cph_bulk_means - 1`, a fraction between zero and one.
- `depth` and its bounds retain the source's negative offsets below cloud top,
  in metres, with `positive="up"`. Level numbering starts at zero.
- Seven source rows have entirely missing bin coordinates. The shared geometry
  is recovered from agreeing finite coordinates in other rows; measurements
  are retained with their original missing values.
- `cth_deviation` is copied, including the source's correction:
  `pavi_cth_col + ct_depth - dardar_cth`.
- `cloud_type` uses integer category flags documented in `flag_values` and
  `flag_meanings`; 688 missing classifications remain missing. Classification
  is available only in daytime.

## CDO and ncview

Profiles `Z`, `dardar_temp` and `dardar_IF` are stored as **(level, idx)**.
Full-data testing found that CDO skips these variables in the originally
requested (idx, level) order. Read them in that order in pandas-style code
using `dataset.Z.transpose("idx", "level")`.

CDO reads and copies all profile values, but does not recognize auxiliary
`time(idx)` as a temporal axis. Temporal CDO operators are unsupported.
CDO reports these coordinate warnings:

```text
Inconsistent variable definition for depth_bounds!
Coordinates variable time can't be assigned!
Coordinates variable depth can't be assigned!
```

CDO uses the zero-based `level` coordinate; consult `depth` for physical
offsets. The CF bounds and auxiliary coordinates are retained for CF-aware
readers. Do not rely on CDO copies to preserve all auxiliary metadata.

```sh
cdo -s infon -selname,Z,dardar_temp,dardar_IF publication_data/bulk_data_colocated.nc
ncview publication_data/bulk_data_colocated.nc
```

## Validation

Validation completed on 2026-10-28:

- IOOS Compliance Checker 6.1.0, `cf:1.10`: all tests passed.
- Every exported variable, timestamp, category and missing value compared
  successfully against the parquet source and specified transformations.
- CDO selected and copied all three profiles without changing any value or NaN.
- `ncdump -k` confirmed NetCDF4 format.
- ncview connected to XQuartz and remained running during an eight-second
  startup test; the test process was then terminated. Local font/input-method
  warnings appeared. Interactive rendering was not visually inspected.
- Six validation fixtures pass:

```sh
/opt/miniconda3/envs/gte_env/bin/python -m unittest discover -s publication_data -v
```

The fixtures cover invalid history indices, conflicting geometry, inconsistent
profile lengths, missing columns, unknown categories, and retained rows with
missing geometry or category labels. The external CF checker was installed
separately in `/private/tmp/msgi-cf-checker`; it is not an export dependency.
