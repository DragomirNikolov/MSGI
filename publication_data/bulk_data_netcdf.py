"""Export colocated cloud observations as a CF NetCDF4 file.

Run with the gte_env Python environment, which supplies pandas, pyarrow,
numpy, netCDF4 and xarray. CDO can inspect the profiles, but does not recognize
the auxiliary time(idx) coordinate as an axis for temporal operators.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "plotting/Publication_figures/data/observations/bulk_data_filtered.parquet"
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("DARDAR_filtered.nc")
CLOUD_TYPES = (
    "Cirrus", "Cirrostratus", "Deep convection", "Altocumulus", "Altostratus",
    "Nimbostratus", "Cumulus", "Stratocumulus", "Stratus",
)
HISTORIES = {
    "lat": ("lat_hist", "Mean PAVI cloud latitude", "degrees_north"),
    "lon": ("lon_hist", "Mean PAVI cloud longitude", "degrees_east"),
    "pavi_cth": ("cth_hist", "Cloud top height from PAVI, whole cloud", "m"),
    "pavi_cot": ("cot_hist", "Cloud optical thickness from PAVI", "1"),
    "pavi_ctt": ("ctt_hist", "Cloud top temperature from PAVI, whole cloud", "K"),
    "pavi_cth_col": ("val_pix_claas_cth_hist", "Cloud top height from PAVI, colocated pixels", "m"),
    "dardar_cth": ("val_cth_hist", "DARDAR cloud top height", "m"),
    "pavi_IF": ("ice_frac_hist", "Cloud ice fraction from PAVI, whole cloud", "1"),
}
PROFILES = {
    "Z": ("Z_bulk_means", "Mean radar reflectivity", "dBZ"),
    "dardar_temp": ("temp_bulk_means", "Mean DARDAR temperature at levels below cloud top", "K"),
    "dardar_IF": ("cph_bulk_means", "Ice fraction from DARDAR", "1"),
}
SCALARS = {
    "rel_time": ("rel_time_min", "Time relative to glaciation (t_peak)", "min"),
    "dardar_ctt": ("val_ctt", "DARDAR cloud top temperature", "K"),
    "ct_depth": ("ct_depth", "Cloud top depth", "m"),
    "cth_deviation": ("cth_deviation", "Difference in cloud top height between PAVI and DARDAR", "m"),
}
GEOMETRY = ("bulk_level_offset_top_m", "bulk_level_offset_bottom_m", "bulk_level_offset_mid_m")


def _integers(values, name):
    a = np.asarray(values, dtype="float64")
    if not np.all(np.isfinite(a)) or np.any(a != np.floor(a)):
        raise ValueError(f"{name} must contain finite integers")
    limits = np.iinfo(np.int32)
    if np.any(a < limits.min) or np.any(a > limits.max):
        raise ValueError(f"{name} exceeds the exported int32 range")
    return a.astype("int32")


def _profiles(frame, column, length=None):
    arrays = [np.asarray(a, dtype="float64") for a in frame[column]]
    if any(a.ndim != 1 for a in arrays):
        raise ValueError(f"{column}: expected one-dimensional profiles")
    length = len(arrays[0]) if length is None else length
    if not length or any(len(a) != length for a in arrays):
        raise ValueError(f"{column}: inconsistent profile lengths (expected {length})")
    return np.stack(arrays)


def build_dataset(frame: pd.DataFrame, source: str = "") -> xr.Dataset:
    """Validate and convert a dataframe without filtering or reordering rows."""
    required = {"rel_ind", "Glac_peak_ind", "colocation_time", "Cloud type", *GEOMETRY}
    required.update(spec[0] for mapping in (HISTORIES, PROFILES, SCALARS) for spec in mapping.values())
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("Input dataframe is empty")
    if not frame.index.is_unique:
        raise ValueError("Colocation indices must be unique")
    idx = _integers(frame.index, "idx")
    timestep = (_integers(frame.rel_ind, "rel_ind").astype("int64")
                + _integers(frame.Glac_peak_ind, "Glac_peak_ind"))

    geometry = [_profiles(frame, c) for c in GEOMETRY]
    length = geometry[0].shape[1]
    if any(a.shape[1] != length for a in geometry):
        raise ValueError("Bin geometry has inconsistent profile lengths")
    shared = []
    for column, array in zip(GEOMETRY, geometry):
        if np.isinf(array).any():
            raise ValueError(f"{column}: infinite bin geometry")
        reference = []
        for j in range(length):
            finite = array[:, j][np.isfinite(array[:, j])]
            if not len(finite) or not np.all(finite == finite[0]):
                raise ValueError(f"{column}: conflicting or entirely missing geometry at level {j}")
            reference.append(finite[0])
        shared.append(np.asarray(reference))
    top, bottom, mid = shared
    if (np.any(top <= bottom) or not np.allclose(mid, (top + bottom) / 2)
            or (length > 1 and (np.any(np.diff(mid) >= 0) or not np.allclose(bottom[:-1], top[1:])))):
        raise ValueError("Invalid or non-contiguous cloud-relative bins")

    coords = {
        "idx": ("idx", idx, {"long_name": "Index of colocation in source pandas dataframe", "units": "1"}),
        "level": ("level", np.arange(length, dtype="int32"), {"long_name": "Level from cloud top (zero based)", "units": "1"}),
        "depth": ("level", mid, {"long_name": "Signed vertical offset from cloud top at bin midpoint", "units": "m", "positive": "up", "bounds": "depth_bounds", "source_column": GEOMETRY[2], "comment": "Negative values are below cloud top; zero is cloud top."}),
    }
    data = {
        "depth_bounds": (("level", "nv"), np.column_stack((top, bottom)), {"units": "m", "source_columns": ", ".join(GEOMETRY[:2])}),
    }
    for name, (column, description, units) in HISTORIES.items():
        values = []
        for row_idx, t, history in zip(idx, timestep, frame[column]):
            a = np.asarray(history)
            if a.ndim != 1 or t < 0 or t >= len(a):
                raise ValueError(f"{column}: invalid history index {t} at colocation {row_idx}")
            values.append(a[t])
        data[name] = ("idx", np.asarray(values, dtype="float64"), {"long_name": description, "units": units, "source_column": f"{column}[rel_ind + Glac_peak_ind]"})
    for mapping, dims in ((PROFILES, ("idx", "level")), (SCALARS, ("idx",))):
        for name, (column, description, units) in mapping.items():
            values = _profiles(frame, column, length) if mapping is PROFILES else frame[column].to_numpy(dtype="float64")
            if name == "dardar_IF":
                values = values - 1
            data[name] = (dims, values, {"long_name": description, "units": units, "source_column": column})
    times = pd.to_datetime(frame.colocation_time, utc=True)
    if times.isna().any():
        raise ValueError("colocation_time contains missing timestamps")
    coords["time"] = ("idx", times.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"), {"standard_name": "time", "long_name": "Colocation time", "source_column": "colocation_time"})
    for name in ("lat", "lon"):
        coords[name] = data.pop(name)
    unknown = set(frame["Cloud type"].dropna()).difference(CLOUD_TYPES)
    if unknown:
        raise ValueError(f"Unknown cloud types: {sorted(unknown)}")
    flags = frame["Cloud type"].map({c: i + 1 for i, c in enumerate(CLOUD_TYPES)}).fillna(-127).to_numpy(dtype="int8")
    data["cloud_type"] = ("idx", flags, {"long_name": "ISCCP cloud type", "units": "1", "flag_values": np.arange(1, 10, dtype="int8"), "flag_meanings": " ".join(c.lower().replace(" ", "_") for c in CLOUD_TYPES), "comment": "Available only in daytime; missing classifications remain missing.", "source_column": "Cloud type"})
    ds = xr.Dataset(data, coords=coords, attrs={
        "Conventions": "CF-1.10", "title": "Colocated PAVI and DARDAR bulk cloud observations",
        "source": source or "bulk_data_colocated pandas dataframe",
        "history": f"{datetime.now(timezone.utc).isoformat()} exported by bulk_data_netcdf.py",
        "timestep_convention": "timestep = rel_ind + Glac_peak_ind",
        "comment": "Rows retain source order and dataframe indices. Shared bin geometry is recovered from agreeing finite coordinates; missing measurements are preserved. CDO reads profiles but does not use auxiliary time(idx) for temporal operators.",
    })
    ds.lat.attrs["standard_name"] = "latitude"
    ds.lon.attrs["standard_name"] = "longitude"
    for name in ("pavi_IF", "dardar_IF"):
        a = ds[name].values
        if np.isinf(a).any() or np.any((a[np.isfinite(a)] < 0) | (a[np.isfinite(a)] > 1)):
            raise ValueError(f"{name}: ice fractions must be in [0, 1]")
        ds[name].attrs.update(valid_range=np.array([0., 1.]))
    ds.dardar_IF.attrs["comment"] = "cph_bulk_means - 1 converts liquid=1, ice=2 phase means to ice fraction."
    ds.rel_time.attrs["comment"] = "Glaciation-centered relative time; zero is t_peak (Glac_peak_ind)."
    ds = ds.set_coords("rel_time")
    ds.cth_deviation.attrs["comment"] = "Copied from source, including its cloud-top-depth correction: pavi_cth_col + ct_depth - dardar_cth."
    # CDI/CDO requires the horizontal colocation dimension last when reading
    # these profiles. Named dimensions retain the intended scientific mapping.
    for name in PROFILES:
        ds[name] = ds[name].transpose("level", "idx")
    ds.attrs["profile_dimension_order"] = "level, idx (horizontal dimension last for CDO compatibility)"
    return ds


def export_netcdf(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT) -> Path:
    """Read parquet, validate its contents and write a NetCDF4 file."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output must differ from input")
    ds = build_dataset(pd.read_parquet(input_path), source=str(input_path.resolve()))
    encoding = {}
    for name, var in ds.variables.items():
        encoding[name] = {"_FillValue": None}
        if var.dtype.kind == "f" and name not in ds.coords and name != "depth_bounds":
            encoding[name] = {"dtype": "float64", "_FillValue": -9999.0}
    encoding["cloud_type"] = {"dtype": "int8", "_FillValue": np.int8(-127)}
    encoding["time"] = {"dtype": "float64", "units": "seconds since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian", "_FillValue": None}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(output_path, engine="netcdf4", format="NETCDF4", encoding=encoding)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(export_netcdf(args.input, args.output))


if __name__ == "__main__":
    main()
