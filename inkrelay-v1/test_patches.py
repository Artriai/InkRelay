"""Offline CT pairing, exposure of missing inputs and rejection of flagged sources."""

import unittest

from patches import read_patch


class PairedTiles(unittest.TestCase):
    def test_actual_ct(self):
        x = read_patch("0139_2", 7, 9)
        self.assertEqual(x["ct"].shape, (28, 128, 128))
        self.assertGreater(int(x["ct"].max()), 0)
        self.assertEqual(int(x["loss_mask"].sum()), 16384)
        self.assertEqual(int((x["ink"] & x["loss_mask"]).sum()), 12384)
        self.assertFalse(x["has_validation"])

    def test_missing_ct_is_not_zero(self):
        with self.assertRaises(FileNotFoundError):
            read_patch("0139_2", 0, 0)

    def test_upstream_warning(self):
        with self.assertRaisesRegex(ValueError, "mesh disagreement"):
            read_patch("1667_4", 0, 0)

    def test_bounds(self):
        with self.assertRaises(IndexError):
            read_patch("0139_2", -1, 0)


if __name__ == "__main__":
    unittest.main()
