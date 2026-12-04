"""训练数据检查与部署预处理协议导出。"""
import json
from pathlib import Path

import cv2
import numpy as np

from classifier_preprocess import LABELS, TARGET_IDS, PREPROCESS_VERSION
from common import IMG_EXTS


def check_dataset(root):
    """在加载模型前检查全部图像,拒绝旧宽图、彩色图及预处理后的64方图。"""
    root = Path(root)
    counts = {}
    for split in ('train', 'val'):
        folder = root / split
        actual = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
        if actual != list(LABELS):
            raise ValueError(f'{split}: expected {list(LABELS)}, got {actual}')
        counts[split] = {}
        for label in LABELS:
            files = sorted(p for p in (folder / label).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if not files:
                raise ValueError(f'{split}/{label}: no images')
            for path in files:
                gray = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if gray is None or gray.dtype != np.uint8 or gray.shape != (32, 26):
                    raise ValueError(f'{path}: expected uint8 grayscale HxW=32x26, got {None if gray is None else gray.shape}')
            counts[split][label] = len(files)
    return counts


def write_protocol(folder, names):
    if names != list(LABELS):
        raise ValueError(f'Unexpected model labels: {names}')
    folder = Path(folder)
    classes = [dict(index=i, label=label, target_id=TARGET_IDS[i]) for i, label in enumerate(names)]
    (folder / 'classes.json').write_text(json.dumps(classes, indent=2), encoding='utf-8')
    protocol = dict(
        version=PREPROCESS_VERSION, crop_version='v2-small-only-26x32',
        all_small_plates=True, roi_hw=[32, 26], warp_wh=[32, 32],
        light_y=[9, 21], crop_left_right=[3, 3], crop_top_bottom=[0, 0],
        warp_interpolation='INTER_LINEAR', warp_border=0,
        grayscale='COLOR_BGR2GRAY', resize_interpolation='INTER_LINEAR_EXACT',
        resize_rounding='integer round half up', resized_wh=[52, 64],
        padding_ltrb=[6, 0, 6, 0], padding_value=0,
        dtype='float32', input_shape=[1, 3, 64, 64], output_shape=[1, 3],
        channels='three identical grayscale channels', scale='1/255 exactly once',
        mean=[0, 0, 0], std=[1, 1, 1], output='softmax probabilities',
        preprocessing_in_onnx=False, random_augmentation=False, classes=classes,
    )
    (folder / 'preprocess.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
