"""全小板裁剪约束与上下图案保留。"""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from crop import extract_number


class CropTests(unittest.TestCase):
    def test_small_full_height_and_width(self):
        img = np.zeros((32,32,3), np.uint8)
        img[:,3:29] = 80
        img[0,3:29] = 180
        img[-1,3:29] = 240
        out = extract_number(img, [(0,9),(31,9),(31,21),(0,21)], 0)
        np.testing.assert_array_equal(out, img[:,3:29,0])

    def test_large_branch_rejected(self):
        with self.assertRaises(ValueError):
            extract_number(np.zeros((32,54,3), np.uint8), [(0,9),(53,9),(53,21),(0,21)], 1)


if __name__ == '__main__':
    unittest.main()
