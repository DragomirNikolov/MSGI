"""Validation fixtures: python -m unittest discover -s publication_data."""

import unittest

import numpy as np
import pandas as pd

from bulk_data_netcdf import CLOUD_TYPES, HISTORIES, PROFILES, SCALARS, build_dataset


class ExportValidationTests(unittest.TestCase):
    def frame(self):
        data = {column: [[1., 1., 1.], [1., 1., 1.]]
                for column, _, _ in (*HISTORIES.values(), *PROFILES.values())}
        data.update({column: [0., 0.] for column, _, _ in SCALARS.values()})
        data.update({
            "rel_ind": [-1, 0], "Glac_peak_ind": [1, 1],
            "colocation_time": pd.to_datetime(["2006-01-01", "2006-01-01"]),
            "Cloud type": ["Altostratus", None],
            "bulk_level_offset_top_m": [[0., -120., -240.], [np.nan] * 3],
            "bulk_level_offset_bottom_m": [[-120., -240., -360.], [np.nan] * 3],
            "bulk_level_offset_mid_m": [[-60., -180., -300.], [np.nan] * 3],
        })
        return pd.DataFrame(data, index=[4, 19])

    def test_missing_geometry_and_cloud_category_preserve_rows(self):
        ds = build_dataset(self.frame())
        np.testing.assert_array_equal(ds.idx, [4, 19])
        np.testing.assert_array_equal(ds.depth, [-60., -180., -300.])
        self.assertEqual(ds.cloud_type.values.tolist(), [CLOUD_TYPES.index("Altostratus") + 1, -127])
        self.assertEqual(ds.Z.dims, ("level", "idx"))
        self.assertIn("rel_time", ds.coords)
        np.testing.assert_array_equal(ds.dardar_IF, np.zeros((3, 2)))

    def test_invalid_history_indices(self):
        for value in (-2, 10, 0.5):
            with self.subTest(value=value):
                frame = self.frame()
                frame["rel_ind"] = [value, 0]
                with self.assertRaises(ValueError):
                    build_dataset(frame)

    def test_inconsistent_profile_lengths(self):
        frame = self.frame()
        frame.at[4, "Z_bulk_means"] = [1., 2.]
        with self.assertRaisesRegex(ValueError, "profile lengths"):
            build_dataset(frame)

    def test_conflicting_geometry(self):
        frame = self.frame()
        frame.at[19, "bulk_level_offset_mid_m"] = [-61., -180., -300.]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            build_dataset(frame)

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            build_dataset(self.frame().drop(columns="val_ctt"))

    def test_unknown_cloud_category(self):
        frame = self.frame()
        frame.loc[4, "Cloud type"] = "Unknown cloud"
        with self.assertRaisesRegex(ValueError, "Unknown cloud types"):
            build_dataset(frame)


if __name__ == "__main__":
    unittest.main()
