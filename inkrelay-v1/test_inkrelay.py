"""Tests for chart conventions, orientation, fail-closed masks and a real offline regeneration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geometry import Chart, Transfer
from relay import raster, read, run
from verify import verify

HERE = Path(__file__).resolve().parent


def flat(shift=(0.0, 0.0), z=0.0, reverse=False):
    y, x = np.mgrid[0:36, 0:36].astype(float) * 16.0
    if reverse:
        x = x[:, ::-1]
    xyz = np.stack(
        (
            x + 200 + shift[1],
            y + 300 + shift[0],
            200 + z + 0.012 * y + 0.018 * x + 0.012 * shift[0] + 0.018 * shift[1],
        ),
        axis=-1,
    )
    return Chart(xyz, np.array([1 / 16, 1 / 16]), np.array([576, 576]))


class GeometryTests(unittest.TestCase):
    def test_known_shift(self):
        tr = Transfer(flat(), flat((4, -6)), 9.0)
        pts = np.array([[68.0, 100.0], [260.0, 250.0], [122.0, 146.0]])
        q, valid, dist, cycle, z = tr.project(pts)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(q, pts + [4, -6], atol=1e-5)
        self.assertLess(dist.max(), 1e-5)

    def test_wrong_layer(self):
        with self.assertRaises(ValueError):
            Transfer(flat(), flat(z=40), 9)

    def test_mirrored_chart(self):
        with self.assertRaises(ValueError):
            Transfer(flat(), flat(reverse=True), 3)

    def test_hole(self):
        dst = flat()
        dst.xyz[9:13, 10:13] = -1
        tr = Transfer(flat(), dst, 5.0)
        _, ok, _, _, _ = tr.project(np.array([[170.0, 180.0], [350.0, 250.0]]))
        self.assertEqual(ok.tolist(), [False, True])

    def test_local_jump(self):
        dst = flat()
        dst.xyz[6:15, 8:17, 2] += 13.0
        tr = Transfer(flat(), dst, 4.0)
        _, ok, _, _, _ = tr.project(np.array([[170.0, 180.0], [350.0, 250.0]]))
        self.assertEqual(ok.tolist(), [False, True])

    def test_grid_phase_and_channels(self):
        tr = Transfer(flat(), flat((4, -6)), 9.0)

        class Toy:
            def region(self, lo, hi):
                y, x = np.mgrid[lo[0] * 512 : hi[0] * 512, lo[1] * 512 : hi[1] * 512]
                return ((y + 3 * x) % 8).astype(np.uint8)

        out = raster(tr, Toy(), (0, 0))
        y, x = np.mgrid[32:488, 32:488]
        np.testing.assert_array_equal(
            out[32:488, 32:488], ((y + 4 + 3 * (x - 6)) % 8).astype("u1")
        )

    def test_missing_and_orientation(self):
        m = flat()
        m.xyz[:] = -1
        with self.assertRaises(ValueError):
            Transfer(m, flat(), 4)


class RealFixture(unittest.TestCase):
    def test_offline_raster(self):
        key = "0139_2"
        ref = HERE / "data" / key
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / key
            meta = run(read(HERE / "catalog.json")[key], HERE / "example", dest)
            self.assertEqual(meta["target_nonzero_px"], [392420, 1064050])
            import zlib

            aa = {
                p.relative_to(dest): zlib.decompress(p.read_bytes())
                for p in dest.glob("*.zarr/0/[0-9]*/[0-9]*")
            }
            bb = {
                p.relative_to(ref): zlib.decompress(p.read_bytes())
                for p in ref.glob("*.zarr/0/[0-9]*/[0-9]*")
            }
            self.assertEqual(set(aa), set(bb))
            for k in aa:
                self.assertTrue(aa[k] == bb[k], str(k))
            self.assertEqual(verify(tmp)["sets"], 1)


if __name__ == "__main__":
    unittest.main()
