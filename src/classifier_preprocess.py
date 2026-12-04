"""Training/export reference for ArmorClassifier.cpp; no Ultralytics defaults.

Production/training input: uint8 grayscale small-plate v2 ROI, HxW=32x26.
The low-level crop/letterbox helpers retain generic geometry for regression.
Output: contiguous float32 CHW, in [0, 1], without a batch dimension.
Do not apply ToTensor/Normalize or a second resize after this function.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PREPROCESS_VERSION = "armor-gray-letterbox64-v1"
LABELS = ("3", "4", "sentry")
TARGET_IDS = (3, 4, 7)


def crop_number(bgr: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    """BGR image + [TL,TR,BR,BL] lightbar ends -> v2 grayscale ROI.

    size is 0 for small and 1 for large. Matches the production warp, including
    black out-of-image borders. Existing v2 dataset crops skip this step.
    """
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("crop_number expects a nonempty uint8 BGR image")
    quad = np.asarray(corners, dtype=np.float32)
    if size not in (0, 1) or quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError("invalid size/corners")
    if not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 1:
        raise ValueError("degenerate armor quadrilateral")
    width, margin = (54, 7) if size == 1 else (32, 3)
    src = quad[[3, 0, 1, 2]]
    dst = np.array([[0, 21], [0, 9], [width - 1, 9], [width - 1, 21]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        bgr, matrix, (width, 32), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return cv2.cvtColor(warped[:, margin:width - margin], cv2.COLOR_BGR2GRAY)


def letterbox_gray(gray: np.ndarray) -> np.ndarray:
    """Resize long edge to 64, round half up, pad with zero; uint8 HxW."""
    if gray.dtype != np.uint8 or gray.ndim != 2 or not gray.size:
        raise ValueError("letterbox_gray expects a nonempty uint8 grayscale ROI")
    height, width = gray.shape
    longest = max(height, width)
    new_w = max(1, (width * 64 + longest // 2) // longest)
    new_h = max(1, (height * 64 + longest // 2) // longest)
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR_EXACT)
    left, top = (64 - new_w) // 2, (64 - new_h) // 2
    return cv2.copyMakeBorder(
        resized, top, 64 - new_h - top, left, 64 - new_w - left,
        cv2.BORDER_CONSTANT, value=0,
    )


def preprocess(gray: np.ndarray) -> np.ndarray:
    """Return CHW float32, the exact geometric contract used in C++."""
    padded = letterbox_gray(gray)
    normalized = padded.astype(np.float32) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(np.repeat(normalized[None], 3, axis=0))


class GrayscaleLetterbox64:
    """Pickleable PIL/NumPy -> torch CHW transform for ClassificationDataset.

    Assign as the entire dataset.torch_transforms for train/val/test.
    A grayscale crop loaded as RGB by Ultralytics has three equal channels.
    All 3/4/sentry targets are small plates. Reject large-plate crops, color
    data and already resized/padded data to expose dataset mistakes.
    """
    def __call__(self, image):
        import torch

        gray = np.asarray(image)
        if gray.ndim == 3 and gray.shape[2] == 3:
            if not (np.array_equal(gray[..., 0], gray[..., 1]) and
                    np.array_equal(gray[..., 0], gray[..., 2])):
                raise ValueError("training expects grayscale v2 crops, not color images")
            gray = gray[..., 0]
        if gray.shape != (32, 26):
            raise ValueError(f"all classes are small plates: expected v2 ROI HxW=32x26, got {gray.shape}")
        return torch.from_numpy(preprocess(gray))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roi", type=Path)
    parser.add_argument("tensor", type=Path, help="output .npy, float32 [1,3,64,64]")
    parser.add_argument("--preview", type=Path, help="optional padded grayscale PNG")
    args = parser.parse_args()
    gray = cv2.imread(str(args.roi), cv2.IMREAD_UNCHANGED)
    if gray is None:
        parser.error(f"cannot read {args.roi}")
    np.save(args.tensor, preprocess(gray)[None])
    if args.preview and not cv2.imwrite(str(args.preview), letterbox_gray(gray)):
        raise OSError(f"cannot write {args.preview}")
    print(PREPROCESS_VERSION)


if __name__ == "__main__":
    main()
