#!/usr/bin/env python3
"""数字分类器训练:读 config/train.yaml,用 ultralytics 分类模式训练并导出 ONNX。

前置:src/split.py 已把数据切分成 datasets/train 和 datasets/val。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import CONFIG_DIR, DATASETS_DIR, RUNS_DIR, load_yaml, load_model

from classifier_training import ArmorClassificationTrainer, ArmorClassificationValidator
from classifier_preprocess import LABELS
from protocol import check_dataset, write_protocol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=Path, default=CONFIG_DIR / "train.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.cfg)
    for key in ("epochs", "imgsz", "batch", "device"):
        v = getattr(args, key)
        if v is not None:
            cfg[key] = v

    expected = list(LABELS)
    if cfg['imgsz'] != 64 or cfg['classes'] != expected:
        ap.error('本协议固定 imgsz=64, classes=[3,4,sentry]')
    try:
        print(check_dataset(DATASETS_DIR))
    except ValueError as exc:
        ap.error(str(exc))
    model = load_model(cfg["model"])
    kwargs = {
        "data": str(DATASETS_DIR),
        "epochs": cfg["epochs"],
        "imgsz": cfg["imgsz"],
        "batch": cfg["batch"],
        "device": cfg["device"],
        "project": str(RUNS_DIR),
        "name": cfg.get("name", "digit"),
        "exist_ok": False,
    }
    for key in ("save_period", "patience", "amp", "workers", "seed"):
        if key in cfg:
            kwargs[key] = cfg[key]
    model.train(trainer=ArmorClassificationTrainer, **kwargs)

    # 导出 ONNX(用实际保存目录,兼容 exist_ok 自动加后缀 digit-2 等)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    trained = load_model(best)
    names = [trained.names[i] for i in range(len(trained.names))]
    if names != expected:
        raise RuntimeError(f'模型输出类别异常: {names}, 期望 {expected}')
    write_protocol(best.parent, names)
    trained.val(validator=ArmorClassificationValidator, data=str(DATASETS_DIR),
                imgsz=64, device=cfg['device'], project=str(model.trainer.save_dir), name='best_val')
    onnx_path = trained.export(format="onnx", imgsz=64, batch=1, dynamic=False, half=False, simplify=False)
    from compare_exports import compare_exports
    compare_exports(best, onnx_path)
    print(f"\n导出完成:{best.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
