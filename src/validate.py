#!/usr/bin/env python3
"""用部署 Letterbox 协议验证 PT/ONNX;不要使用默认 yolo val 中心裁剪。"""
import argparse
from pathlib import Path

from common import DATASETS_DIR, RUNS_DIR, load_model
from classifier_training import ArmorClassificationValidator
from classifier_preprocess import LABELS
from protocol import check_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=DATASETS_DIR)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    print(check_dataset(args.data))
    model = load_model(args.model)
    results = model.val(validator=ArmorClassificationValidator, data=str(args.data.resolve()),
                        imgsz=64, device=args.device, batch=1, workers=0,
                        project=str(RUNS_DIR), name='letterbox_val')
    names = model.names
    if [names[i] for i in range(len(names))] != list(LABELS):
        raise ValueError(f'Unexpected labels: {names}')
    print(results.results_dict)


if __name__ == '__main__':
    main()
