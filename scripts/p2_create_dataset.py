"""p2: 후처리된 키포인트 → 학습·검증·시험 데이터셋

- 학습·검증은 '영상 단위'로 나눈다. 한 영상의 조각이 양쪽에 들어가지 않는다.
- 시험(test)은 data/test_keypoints에서 온 영상만 쓴다. 학습·검증에는 절대 섞지 않는다.
- 라벨: data/labels.csv에 구간이 적힌 영상은 그 구간만, 없으면 폴더 이름(클래스)으로 영상 전체.
  창(window) 하나는 한 클래스가 80% 이상일 때만 쓰고, 경계에 걸친 창은 버린다.

주요 옵션 (실험마다 바꾸는 것)
  --feat raw|norm|motion|dyn|dynarm   입력 특징 (utils/common.py 설명 참고)
  --seq 30 --stride 15     창 길이와 간격 (30fps 기준, 30 = 1초)
  --smooth 1               이동 평균 창 크기 (1 = 안 함)
  --mirror                 학습 데이터에 좌우 반전 영상을 추가 (왼손잡이 보강)
  --max-per-video 0        영상 하나에서 뽑는 창 수 상한 (0 = 제한 없음). 긴 영상 하나가 클래스를 독차지하는 것 방지
  --n-folds 5 --fold 0     영상 단위 교차 검증용 분할 (run_cv.py가 사용). 모든 영상이 한 번씩 검증에 들어간다

실행 예:  python scripts/p2_create_dataset.py --feat raw --tag baseline
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import (CLASSES, DATASET, PROCESSED, TARGET_FPS, frame_labels,  # noqa: E402
                          make_features, mirror, read_labels_csv, save_json, smooth,
                          window_label, windows)


def video_windows(path, segs, args, do_mirror=False):
    z = np.load(path)
    times, motion, valid = z["times"], z["motion"].astype(np.float64), z["valid"]
    if do_mirror:
        motion = mirror(motion)
    motion = smooth(motion, args.smooth)
    feats = make_features(motion, args.feat, TARGET_FPS).astype(np.float32)
    folder_cls = path.parent.name
    lab = frame_labels(times, segs.get(path.stem), folder_cls)
    X, y, idx = [], [], []
    for s, e in windows(len(times), args.seq, args.stride):
        c = window_label(lab, valid, s, e)
        if c < 0:
            continue
        X.append(feats[s:e]); y.append(c); idx.append((path.stem, float(times[s]), float(times[e - 1])))
    return X, y, idx


def cap(X, y, idx, k, rng):
    if k <= 0 or len(X) <= k:
        return X, y, idx
    keep = sorted(rng.choice(len(X), k, replace=False))
    return [X[i] for i in keep], [y[i] for i in keep], [idx[i] for i in keep]


def source_of(stem):
    """사람별·영역별로 잘라 낸 조각 이름에서 원본 영상 이름을 돌려준다."""
    return re.sub(r"(_(crop|mid|right|left|black|grey))+$", "", stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="raw", choices=["raw", "norm", "motion", "dyn", "dynarm"])
    ap.add_argument("--seq", type=int, default=30)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--max-per-video", type=int, default=0)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--n-folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="저장 폴더 이름 (기본: 옵션으로 자동)")
    args = ap.parse_args()
    tag = args.tag or f"{args.feat}_s{args.seq}_sm{args.smooth}{'_mir' if args.mirror else ''}"
    out = DATASET / tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    segs = read_labels_csv()

    # ---- 학습·검증: 클래스 폴더별로 '원본 영상' 단위 분할
    # 한 원본 영상에서 사람별로 잘라 낸 조각(_mid/_right, _black/_grey, _crop)은 같은 묶음으로 묶어
    # 학습과 검증에 나뉘어 들어가지 않게 한다 (같은 장면·촬영 세션이 양쪽에 새지 않도록).
    split_files = {"train": [], "val": []}
    for cls in CLASSES:
        paths = sorted((PROCESSED / "train" / cls).glob("*.npz"))
        groups = {}
        for pth in paths:
            groups.setdefault(source_of(pth.stem), []).append(pth)
        keys = sorted(groups)
        if len(keys) < 2:
            print(f"경고: '{cls}' 원본 영상이 {len(keys)}개뿐입니다 (검증 분할에 최소 2개 필요).")
            split_files["train"] += paths
            continue
        order = np.random.default_rng(args.seed).permutation(len(keys))
        if args.n_folds > 1:
            val_idx = set(order[args.fold::args.n_folds].tolist())
        else:
            n_val = min(max(1, round(len(keys) * args.val_ratio)), len(keys) - 1)
            val_idx = set(order[:n_val].tolist())
        for i, key in enumerate(keys):
            split_files["val" if i in val_idx else "train"] += groups[key]
    split_files["test"] = sorted((PROCESSED / "test").glob("*/*.npz"))

    meta = {"args": vars(args), "classes": CLASSES, "videos": {}, "windows": {}}
    for split, paths in split_files.items():
        X, y, idx = [], [], []
        for p in paths:
            a, b, c = video_windows(p, segs, args)
            if split != "test":
                a, b, c = cap(a, b, c, args.max_per_video, rng)
            X += a; y += b; idx += c
            if split == "train" and args.mirror:
                a, b, c = video_windows(p, segs, args, do_mirror=True)
                a, b, c = cap(a, b, c, args.max_per_video, rng)
                X += a; y += b; idx += [(n + "_mirror", s, e) for n, s, e in c]
        meta["videos"][split] = [f"{p.parent.name}/{p.stem}" for p in paths]
        meta["windows"][split] = {CLASSES[k]: v for k, v in sorted(Counter(y).items())}
        if not X:
            print(f"{split}: 창 0개")
            continue
        np.save(out / f"X_{split}.npy", np.stack(X).astype(np.float32))
        np.save(out / f"y_{split}.npy", np.asarray(y, dtype=np.int64))
        save_json(idx, out / f"index_{split}.json")
        print(f"{split:5s}: 영상 {len(paths):2d}개, 창 {len(X):5d}개 {meta['windows'][split]}  "
              f"입력 모양 {np.stack(X).shape}")

    # 영상 수(사람이 보기 좋게)
    per_cls = defaultdict(dict)
    for split, vids in meta["videos"].items():
        for v in vids:
            c = v.split("/")[0]
            per_cls[c][split] = per_cls[c].get(split, 0) + 1
    meta["videos_per_class"] = per_cls
    save_json(meta, out / "meta.json")
    save_json({c: i for i, c in enumerate(CLASSES)}, out / "labels.json")
    print(f"\n영상 수: {dict(per_cls)}\n저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
