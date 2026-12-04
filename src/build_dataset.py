#!/usr/bin/env python3
"""从视频批量生成数字分类训练数据(灰度小图)。

流程:读 video/<类>/ 的视频 -> 抽帧(跳帧防过拟合) -> YOLO 检测装甲板 -> 灯条匹配
     -> 透视拉正 -> 裁中心数字区(灰度) -> 存 data/<类>/<视频名>__f<帧号>.png。

处理的是"数字/图案"(颜色无关),所以红蓝装甲板都会裁(检测到哪个颜色就用哪个颜色配对)。

用法:
    python3 src/build_dataset.py sentry [--step 7] [--limit 99999]
    python3 src/build_dataset.py --all --step 7
"""
import argparse
import os
import json
from pathlib import Path

from common import backup_existing
from crop import extract_number, CROP_VERSION

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, '..', 'rmv_autoaim_lxy', 'detect', 'models', 'armor_detector.onnx')

# ---- 灯条/配对参数(和 C++ LightBarExtractor / test_match.py 一致) ----
GRAY_THRES = 120
AREA_THRES = 50
RATIO_THRES = 2.2
MAX_TILT = 45
BOX_PAD = 0.10
PARALLEL_THRES = 15.0
LEN_RATIO_THRES = 0.7


def find_lights(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, GRAY_THRES, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lights = []
    for c in contours:
        if len(c) < 5:
            continue
        area = cv2.contourArea(c)
        if area < AREA_THRES:
            continue
        rr = cv2.minAreaRect(c)
        w, h = rr[1]
        if min(w, h) < 1.0:
            continue
        if max(w, h) / min(w, h) < RATIO_THRES:
            continue
        boxpts = cv2.boxPoints(rr)
        mid, lens = [], []
        for k in range(4):
            a, b = boxpts[k], boxpts[(k + 1) % 4]
            mid.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            lens.append(float(np.hypot(b[0] - a[0], b[1] - a[1])))
        order = sorted(range(4), key=lambda k: lens[k])
        top, bottom = mid[order[0]], mid[order[1]]
        if top[1] > bottom[1]:
            top, bottom = bottom, top
        length = float(np.hypot(bottom[0] - top[0], bottom[1] - top[1]))
        tilt = abs(90 - abs(float(np.degrees(np.arctan2(bottom[1] - top[1], bottom[0] - top[0])))))
        if tilt > MAX_TILT:
            continue
        pts = c.reshape(-1, 2)
        sum_r = int(roi[pts[:, 1], pts[:, 0], 2].sum())
        sum_b = int(roi[pts[:, 1], pts[:, 0], 0].sum())
        color = 1 if sum_r > sum_b * 1.2 else (2 if sum_b > sum_r * 1.2 else 0)
        lights.append(dict(top=top, bottom=bottom,
                           center=((top[0] + bottom[0]) / 2, (top[1] + bottom[1]) / 2),
                           length=length, width=area / max(length, 1e-3),
                           tilt=tilt, color=color))
    return lights


def match_lights(lights, dc):
    target = [l for l in lights if l['color'] == dc]
    if len(target) < 2:
        return None
    target.sort(key=lambda l: l['width'] * l['length'], reverse=True)
    for i in range(len(target)):
        for j in range(i + 1, len(target)):
            a, b = target[i], target[j]
            left, right = (a, b) if a['center'][0] < b['center'][0] else (b, a)
            par = abs(left['tilt'] - right['tilt'])
            lr = min(left['length'], right['length']) / max(left['length'], right['length'])
            if par < PARALLEL_THRES and lr > LEN_RATIO_THRES:
                # 3/4/sentry 均为小板,不使用灯条间距推断大小。
                return dict(size=0, left=left, right=right,
                            corners=[left['top'], right['top'], right['bottom'], left['bottom']])
    return None


def process_frame(det, frame):
    """检测(红/蓝都试) -> 灯条匹配 -> 拉正,返回灰度图或 None。"""
    rs = det(frame, verbose=False)
    if len(rs[0].boxes) == 0:
        return None
    for b in rs[0].boxes:
        dc = int(b.cls[0])  # 1=红 2=蓝,用检测到的颜色去配对
        if dc not in (1, 2):
            continue
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        pw, ph = int((x2 - x1) * BOX_PAD), int((y2 - y1) * BOX_PAD)
        x0, y0 = max(0, x1 - pw), max(0, y1 - ph)
        xx, yy = min(frame.shape[1], x2 + pw), min(frame.shape[0], y2 + ph)
        if xx <= x0 or yy <= y0:
            continue
        roi = frame[y0:yy, x0:xx]
        lights = find_lights(roi)
        m = match_lights(lights, dc)
        if m is None:
            continue
        c = [(p[0] + x0, p[1] + y0) for p in m['corners']]
        num = extract_number(frame, c, 0)
        return num, 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cls', nargs='?', help='类名,如 sentry;或用 --all')
    ap.add_argument('--all', action='store_true', help='处理 video/ 下所有类')
    ap.add_argument('--step', type=int, default=7, help='抽帧步长')
    ap.add_argument('--limit', type=int, default=99999, help='每类最多保存张数')
    ap.add_argument('--model', type=Path, default=Path(MODEL))
    ap.add_argument('--output', type=Path, default=Path(ROOT) / 'data')
    ap.add_argument('--replace', action='store_true', help='备份并替换已有输出目录')
    args = ap.parse_args()
    if args.step < 1 or args.limit < 1:
        ap.error('--step 和 --limit 必须为正数')
    if args.all == bool(args.cls):
        ap.error('请选择一个类名或 --all')
    if args.cls and (args.cls in ('.', '..') or '/' in args.cls or '\\' in args.cls):
        ap.error('类名必须是 video 下的直接子目录名')
    video_root = Path(ROOT) / 'video'
    classes = sorted(p.name for p in video_root.iterdir() if p.is_dir()) if args.all else [args.cls]
    output = args.output.resolve()
    if output == video_root.resolve() or output in video_root.resolve().parents or video_root.resolve() in output.parents:
        ap.error('输出目录不能与 video 重叠')
    if not args.all and args.replace:
        ap.error('单类生成请使用新 --output; --replace 仅用于 --all 全量替换')
    if not classes:
        ap.error('没有类别目录')
    videos = {}
    for cls in classes:
        videos[cls] = sorted(p for p in (video_root / cls).glob('*')
                             if p.suffix.lower() in ('.avi', '.mp4', '.mkv', '.mov'))
        if len({v.stem for v in videos[cls]}) != len(videos[cls]):
            ap.error(f'{cls}: 视频主文件名重复,请先重命名')
        if not videos[cls]:
            ap.error(f'{cls}: 没有视频')
    if args.output.is_symlink():
        ap.error('输出目录不能是符号链接')
    if args.output.exists() and not args.replace:
        ap.error('输出目录已存在;请指定新 --output 或 --replace (自动备份)')
    # 全部生成成功后才替换正式数据;失败时保留 staging 便于检查。
    import tempfile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.data-build-', dir=args.output.parent))
    det = YOLO(str(args.model), task='detect')
    manifest = []
    for cls in classes:
        out_dir = stage / cls
        out_dir.mkdir()
        saved = 0
        for video in videos[cls]:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise RuntimeError(f'打不开视频: {video}')
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise RuntimeError(f'无法读取视频帧率: {video}')
            idx = 0
            try:
                while saved < args.limit and cap.grab():
                    if idx % args.step == 0:
                        ret, frame = cap.retrieve()
                        if not ret:
                            raise RuntimeError(f'读取失败: {video}, frame={idx}')
                        result = process_frame(det, frame)
                        if result is not None:
                            num, size = result
                            name = f'{video.stem}__f{idx:06d}.png'
                            if not cv2.imwrite(str(out_dir / name), num):
                                raise RuntimeError(f'写入失败: {out_dir / name}')
                            manifest.append(dict(image=f'{cls}/{name}', cls=cls,
                                                 video=str(video.relative_to(video_root)),
                                                 frame=idx, size=size, fps=fps, crop_version=CROP_VERSION))
                            saved += 1
                    idx += 1
            finally:
                cap.release()
            print(f'{cls}: {video.name} 处理完(累计 {saved} 张)', flush=True)
            if saved >= args.limit:
                break
        if saved == 0:
            raise RuntimeError(f'{cls}: 没有有效裁剪图,未替换数据')
    (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.output.exists():
        backup_existing(args.output)
    stage.rename(args.output)
    print(f'完成: {len(manifest)} 张 -> {args.output}')


if __name__ == '__main__':
    main()
