#!/usr/bin/env python3
"""相同 Letterbox 张量分别输入 PyTorch 与 ONNX,检查概率与接口。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from classifier_preprocess import preprocess, LABELS, PREPROCESS_VERSION
from common import DATASETS_DIR, load_model
from protocol import check_dataset


def compare_exports(pt_path, onnx_path, data=DATASETS_DIR, samples_per_class=20, atol=1e-4):
    if samples_per_class < 1 or not np.isfinite(atol) or atol < 0:
        raise ValueError('samples_per_class must be positive and atol nonnegative')
    check_dataset(data)
    model = load_model(pt_path)
    if [model.names[i] for i in range(len(model.names))] != list(LABELS):
        raise ValueError(f'Unexpected PT labels: {model.names}')
    model.model.cpu().float().eval()
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, 64, 64] or inputs[0].type != 'tensor(float)':
        raise ValueError('ONNX input must be float32 [1,3,64,64]')
    if len(outputs) != 1 or outputs[0].shape != [1, 3] or outputs[0].type != 'tensor(float)':
        raise ValueError('ONNX output must be float32 [1,3]')
    metadata = session.get_modelmeta().custom_metadata_map
    import ast
    names = ast.literal_eval(metadata.get('names', '{}'))
    if [names.get(i) for i in range(3)] != list(LABELS):
        raise ValueError(f'Unexpected ONNX labels: {names}')
    checked, mismatches, max_error = 0, 0, 0.0
    for label in LABELS:
        files = sorted((Path(data) / 'val' / label).glob('*.png'))
        for index in np.linspace(0, len(files) - 1, min(samples_per_class, len(files)), dtype=int):
            gray = cv2.imread(str(files[index]), cv2.IMREAD_UNCHANGED)
            tensor = preprocess(gray)[None]
            with torch.inference_mode():
                pt = model.model(torch.from_numpy(tensor))
                pt = (pt[0] if isinstance(pt, tuple) else pt).cpu().numpy()
            onnx = session.run(None, {inputs[0].name: tensor})[0]
            for output in (pt, onnx):
                if output.shape != (1, 3) or not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
                    raise ValueError('Invalid probability output')
                np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-5, rtol=0)
            max_error = max(max_error, float(np.max(np.abs(pt - onnx))))
            mismatches += int(pt.argmax() != onnx.argmax())
            checked += 1
    result = dict(protocol=PREPROCESS_VERSION, samples=checked, max_absolute_error=max_error,
                  argmax_mismatches=mismatches, atol=atol, passed=max_error <= atol and mismatches == 0)
    Path(onnx_path).with_name('export_parity.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if not result['passed']:
        raise RuntimeError(f'PT/ONNX comparison failed: {result}')
    print(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pt', type=Path, required=True)
    ap.add_argument('--onnx', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=DATASETS_DIR)
    ap.add_argument('--samples-per-class', type=int, default=20)
    args = ap.parse_args()
    compare_exports(args.pt, args.onnx, args.data, args.samples_per_class)


if __name__ == '__main__':
    main()
