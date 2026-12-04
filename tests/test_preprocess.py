"""Geometry and C++/Python tensor parity; run after building test_classifier."""
from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from classifier_preprocess import GrayscaleLetterbox64, crop_number, letterbox_gray, preprocess


class ClassifierPreprocessTests(unittest.TestCase):
    def test_full_roi_and_padding(self):
        for shape, content in [((32, 26), (slice(0, 64), slice(6, 58))),
                               ((32, 40), (slice(6, 57), slice(0, 64)))]:
            actual = letterbox_gray(np.full(shape, 255, np.uint8))
            expected = np.zeros((64, 64), np.uint8)
            expected[content] = 255
            np.testing.assert_array_equal(actual, expected)
        edges = np.zeros((32, 26), np.uint8)
        edges[0] = 255
        edges[-1] = 180
        padded = letterbox_gray(edges)
        self.assertEqual(padded[0, 32], 255)
        self.assertEqual(padded[-1, 32], 180)

    def test_v2_crop_and_invalid_inputs(self):
        image = np.full((32, 54, 3), 80, np.uint8)
        corners = [[0, 9], [53, 9], [53, 21], [0, 21]]
        crop = crop_number(image, corners, 1)
        np.testing.assert_array_equal(crop, np.full((32, 40), 80, np.uint8))
        with self.assertRaises(ValueError):
            crop_number(image, np.zeros((4, 2)), 1)
        for bad in [np.empty((0, 26), np.uint8), np.zeros((32, 26), np.float32), image]:
            with self.assertRaises(ValueError):
                preprocess(bad)

    def test_cpp_tensor_parity(self):
        executable = Path(os.environ.get("ARMOR_CPP_TEST", str(Path(__file__).resolve().parents[1] / "build/test_classifier")))
        if not executable.is_file():
            self.skipTest("build/test_classifier is required for C++ parity")
        rng = np.random.default_rng(42)
        # Production shapes, rounding ties, single-pixel short side, identity and downscaling.
        shapes = [(32, 26), (32, 40), (128, 5), (5, 128), (1, 1000), (64, 64), (81, 137)]
        with tempfile.TemporaryDirectory(prefix="classifier-parity-") as tmp:
            source, dest = Path(tmp) / "roi.png", Path(tmp) / "tensor.bin"
            for shape in shapes:
                with self.subTest(shape=shape):
                    gray = rng.integers(0, 256, shape, np.uint8)
                    self.assertTrue(cv2.imwrite(str(source), gray))
                    subprocess.run([str(executable), "--preprocess", str(source), str(dest)], check=True)
                    actual = np.fromfile(dest, np.float32).reshape(64, 64, 3).transpose(2, 0, 1)
                    expected = preprocess(gray)
                    # Exact uint8 resampling; allow only float normalization rounding.
                    np.testing.assert_array_equal(np.rint(actual * 255), np.rint(expected * 255))
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)

    def test_training_transform(self):
        try:
            import torch
            from PIL import Image
        except ImportError:
            self.skipTest("torch and Pillow needed to test training adapter")
        gray = np.arange(32 * 26, dtype=np.uint8).reshape(32, 26)
        actual = GrayscaleLetterbox64()(Image.fromarray(gray).convert("RGB"))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(actual.is_contiguous())
        np.testing.assert_array_equal(actual.numpy(), preprocess(gray))
        with self.assertRaises(ValueError):
            GrayscaleLetterbox64()(np.zeros((64, 64), np.uint8))
        with self.assertRaises(ValueError):
            GrayscaleLetterbox64()(np.zeros((32, 40), np.uint8))

    def test_ultralytics_dataset_paths(self):
        try:
            from ultralytics.cfg import get_cfg
            from classifier_training import ArmorClassificationTrainer, ArmorClassificationValidator
        except ImportError:
            self.skipTest("Ultralytics needed to test trainer/validator dataset adapters")
        from classifier_preprocess import LABELS
        # Exercise actual dataset loading for train, training-time val and standalone val.
        # All cache files stay in the temporary dataset, not the user's training project.
        with tempfile.TemporaryDirectory(prefix="classifier-dataset-") as tmp:
            gray = np.arange(32 * 26, dtype=np.uint8).reshape(32, 26)
            for label in LABELS:
                folder = Path(tmp) / "images" / label
                folder.mkdir(parents=True)
                self.assertTrue(cv2.imwrite(str(folder / "sample.png"), gray))
            args = get_cfg(overrides={"imgsz": 64, "workers": 0, "cache": False})
            trainer = ArmorClassificationTrainer.__new__(ArmorClassificationTrainer)
            trainer.args, trainer.data = args, {"names": dict(enumerate(LABELS))}
            validator = ArmorClassificationValidator.__new__(ArmorClassificationValidator)
            validator.args, validator.names = args, trainer.data["names"]
            datasets = [trainer.build_dataset(str(Path(tmp) / "images"), mode)
                        for mode in ("train", "val")]
            datasets.append(validator.build_dataset(str(Path(tmp) / "images")))
            for dataset in datasets:
                self.assertIsInstance(dataset.torch_transforms, GrayscaleLetterbox64)
                for i in range(3):
                    sample = dataset[i]
                    self.assertEqual(sample["cls"], i)
                    np.testing.assert_array_equal(sample["img"].numpy(), preprocess(gray))


if __name__ == "__main__":
    unittest.main()
