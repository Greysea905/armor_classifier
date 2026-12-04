#!/usr/bin/env python3
"""视频内连续片段划分 train/val,边界排除邻近训练帧。需要含 fps 的来源清单。"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from common import DATASETS_DIR, IMG_EXTS, backup_existing


def split_video(rows, train_ratio, seed, gap_seconds=0.5, max_val_ratio=0.2):
    """每视频留一个连续验证片段,排除其前后 gap_seconds 内的训练帧。"""
    rows = sorted(rows, key=lambda row: row['frame'])
    fps_values = {float(row['fps']) for row in rows}
    if len(fps_values) != 1 or not all(math.isfinite(fps) and fps > 0 for fps in fps_values):
        raise ValueError('视频帧率缺失或不一致,请重新生成数据')
    frames = [row['frame'] for row in rows]
    if len(set(frames)) != len(frames) or any(f < 0 for f in frames):
        raise ValueError('视频中有重复或非法帧号')
    count = max(1, round(len(rows) * (1 - train_ratio)))
    starts = list(range(len(rows) - count + 1))
    # 同一视频在不同运行、不同类别选择下得到相同的选择顺序。
    rng = random.Random(f"{seed}:{rows[0]['video']}")
    rng.shuffle(starts)
    gap = math.ceil(next(iter(fps_values)) * gap_seconds)
    for start in starts:
        end = start + count
        first, last = frames[start], frames[end - 1]
        plan = []
        for index, row in enumerate(rows):
            if start <= index < end:
                split = 'val'
            elif first - gap <= row['frame'] <= last + gap:
                split = 'excluded'
            else:
                split = 'train'
            plan.append(dict(row, split=split))
        train_count = sum(r['split'] == 'train' for r in plan)
        if train_count and count / (count + train_count) <= max_val_ratio:
            return plan
    raise ValueError(f"{rows[0]['video']}: 隔离后无法满足验证比例上限;需增加视频长度或调整参数")


def make_plan(src, classes, ratio, seed, gap_seconds=0.5, max_val_ratio=0.2):
    records = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
    indexed = {}
    video_classes = {}
    for record in records:
        name = record['image']
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or len(path.parts) != 2:
            raise ValueError(f'非法图片路径: {name}')
        if path.parts[0] != record['cls'] or name in indexed:
            raise ValueError(f'类别不匹配或重复记录: {name}')
        if video_classes.setdefault(record['video'], record['cls']) != record['cls']:
            raise ValueError(f"同一视频被标为多个类别: {record['video']}")
        indexed[name] = record
    plan = []
    for cls in classes:
        images = {p.relative_to(src).as_posix() for p in (src / cls).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS}
        expected = {name for name, r in indexed.items() if r['cls'] == cls}
        if not images or images != expected:
            raise ValueError(f'{cls}: 图片与 manifest 不一致或类别为空;请重新生成数据')
        groups = defaultdict(list)
        for name in sorted(images):
            record = indexed[name]
            groups[record['video']].append(record)
        for video, rows in sorted(groups.items()):
            plan.extend(split_video(rows, ratio, seed, gap_seconds, max_val_ratio))
        counts = {s: sum(r['cls'] == cls and r['split'] == s for r in plan)
                  for s in ('train', 'val', 'excluded')}
        print(f'{cls}: train {counts["train"]} / val {counts["val"]} / 隔离 {counts["excluded"]}')
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', type=Path, required=True)
    ap.add_argument('--classes', default='3,4,sentry')
    ap.add_argument('--ratio', type=float, default=0.85, help='隔离前目标训练比例')
    ap.add_argument('--seed', type=int, default=0, help='连续验证片段的位置种子')
    ap.add_argument('--gap-seconds', type=float, default=0.5, help='验证片段两侧训练帧隔离时长')
    ap.add_argument('--max-val-ratio', type=float, default=0.2, help='隔离后验证集比例上限')
    ap.add_argument('--output', type=Path, default=DATASETS_DIR)
    ap.add_argument('--replace', action='store_true', help='备份并替换整个旧 datasets')
    args = ap.parse_args()
    classes = [c.strip() for c in args.classes.split(',')]
    if not math.isfinite(args.gap_seconds) or args.gap_seconds < 0:
        ap.error('--gap-seconds 必须为非负有限数')
    if not 0 < args.max_val_ratio < 1:
        ap.error('--max-val-ratio 必须在 0 和 1 之间')
    if not 0 < args.ratio < 1:
        ap.error('--ratio 必须在 0 和 1 之间')
    if len(set(classes)) != len(classes) or any(not c or c in ('.', '..') or '/' in c or '\\' in c for c in classes):
        ap.error('--classes 必须是无重复的目录名')
    if args.output.is_symlink():
        ap.error('输出目录不能是符号链接')
    if args.output.exists() and not args.replace:
        ap.error('输出已存在;指定新 --output 或使用 --replace 自动备份')
    src, dst = args.src.resolve(), args.output.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        ap.error('输入与输出目录不能重叠')
    try:
        plan = make_plan(src, classes, args.ratio, args.seed, args.gap_seconds, args.max_val_ratio)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.datasets-build-', dir=dst.parent))
    for row in plan:
        if row['split'] == 'excluded':
            continue
        target = stage / row['split'] / row['image']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / row['image'], target)
    report = dict(method='temporal_block', target_train_ratio=args.ratio, seed=args.seed,
                  gap_seconds=args.gap_seconds, max_val_ratio=args.max_val_ratio,
                  classes=classes, samples=plan)
    (stage / 'split_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if dst.exists():
        backup_existing(dst)
    stage.rename(dst)
    print(f'完成 -> {dst}; 连续片段切分;隔离帧仅保留在 data 中,不参与训练或验证。')


if __name__ == '__main__':
    main()
