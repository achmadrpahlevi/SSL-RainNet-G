import unittest

import numpy as np

from scripts.gpm_crop_utils import (
    aggregate_gpm_to_hourly,
    crop_gpm_spatial_array,
    crop_lat_lon_1d,
    detect_row0_is_north,
    hourly_gpm_mask,
    trim_halfhourly_metadata,
)


class GpmCropUtilsTests(unittest.TestCase):
    def test_hourly_aggregation_sums_precip_but_not_quality_index(self):
        x = np.zeros((4, 2, 2, 2), dtype=np.float32)
        x[:, :, :, 0] = np.array([1.0, 2.0, 10.0, 20.0])[:, None, None]
        x[0, :, :, 1] = 0.9
        x[1, :, :, 1] = 0.7
        x[2, :, :, 1] = 0.8
        x[3, :, :, 1] = 0.6

        hourly = aggregate_gpm_to_hourly(x, time_axis=0, channel_axis=-1)

        np.testing.assert_allclose(hourly[:, 0, 0, 0], np.array([3.0, 30.0], dtype=np.float32))
        np.testing.assert_allclose(hourly[:, 0, 0, 1], np.array([0.7, 0.6], dtype=np.float32))

    def test_hourly_mask_requires_both_half_hours(self):
        mask = np.array([1, 1, 1, 0, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(hourly_gpm_mask(mask), np.array([True, False, False]))

    def test_metadata_is_trimmed_to_hourly_start_labels(self):
        time = np.array(
            [
                "2025-01-01T00:00",
                "2025-01-01T00:30",
                "2025-01-01T01:00",
                "2025-01-01T01:30",
            ],
            dtype="datetime64[m]",
        )
        trimmed = trim_halfhourly_metadata("time", time, hourly_length=2)
        np.testing.assert_array_equal(trimmed, time[::2])

    def test_orientation_detected_from_orographic_contrast(self):
        mean_map = np.full((701, 701), 0.1, dtype=np.float32)
        # Wet West Coast box at its north-up location: lat -43..-44 -> rows
        # 450:500, lon 168.8..170.0 -> cols 190:250.
        mean_map[450:500, 190:250] = 1.0

        row0_north, ratio_n, ratio_s = detect_row0_is_north(mean_map)
        self.assertTrue(row0_north)
        self.assertGreater(ratio_n, ratio_s)

        flipped = mean_map[::-1, :]
        row0_north_f, ratio_n_f, ratio_s_f = detect_row0_is_north(flipped)
        self.assertFalse(row0_north_f)
        self.assertGreater(ratio_s_f, ratio_n_f)

    def test_orientation_ambiguous_raises(self):
        with self.assertRaises(ValueError):
            detect_row0_is_north(np.full((701, 701), 0.5, dtype=np.float32))

    def test_lat_lon_are_cropped_before_generic_keep_path(self):
        lat = np.arange(701, dtype=np.float32)
        lon = np.arange(701, dtype=np.float32)
        np.testing.assert_array_equal(crop_lat_lon_1d("lat", lat, 88, 188, 433, 545), lat[88:188])
        np.testing.assert_array_equal(crop_lat_lon_1d("lon", lon, 88, 188, 433, 545), lon[433:545])

    def test_gpm_spatial_crop_flips_rows_when_source_row0_is_south(self):
        arr = np.arange(701, dtype=np.float32)[:, None] * np.ones((1, 701), dtype=np.float32)

        cropped = crop_gpm_spatial_array(
            arr, 88, 188, 433, 545, h_ax=0, w_ax=1, source_row0_is_north=False
        )

        self.assertEqual(cropped.shape, (100, 112))
        self.assertEqual(float(cropped[0, 0]), 612.0)
        self.assertEqual(float(cropped[-1, 0]), 513.0)


if __name__ == "__main__":
    unittest.main()
