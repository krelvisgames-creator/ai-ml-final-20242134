"""p1_2: 키포인트 후처리

문제와 해결
  - 사람이 안 잡힌 프레임은 .npz에서 통째로 빠진다 → 시간축이 끊긴다.
    : 원래 시간(초)에 맞춰 선형 보간으로 메우고, 0.5초보다 긴 공백은 '쓸 수 없음'으로 표시.
  - 영상마다 fps가 다르다(25·29.97·30·60) → 같은 30프레임이 영상마다 다른 길이의 시간.
    : 모두 30fps로 다시 맞춘다. 이제 30프레임 = 1초.

입력: data/raw_keypoints/<클래스>/*.npz, data/test_keypoints/<클래스>/*.npz  (p1 결과)
출력: data/processed/{train,test}/<클래스>/<이름>.npz  (times, motion, valid)

실행:  python scripts/p1_2_post_processing.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import PROCESSED, RAW_KP, TARGET_FPS, TEST_KP, load_npz, resample  # noqa: E402

DEFAULT_FPS = 30.0   # fps가 저장되지 않은 예전 파일(과제 3 때 뽑은 것)에 쓰는 값


def main():
    n = 0
    for split, src in (("train", RAW_KP), ("test", TEST_KP)):
        for path in sorted(src.glob("*/*.npz")):
            frame_idx, motion, fps = load_npz(path)
            if fps is None:
                fps = DEFAULT_FPS
                print(f"  (fps 없음 → {DEFAULT_FPS}로 가정) {path.name}")
            if len(frame_idx) < 2:
                print(f"  건너뜀(검출 프레임 부족): {path.name}")
                continue
            times, m, valid = resample(frame_idx, motion, fps, TARGET_FPS)
            out = PROCESSED / split / path.parent.name / path.name
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, times=times, motion=m.astype(np.float32), valid=valid, src_fps=fps)
            print(f"{split:5s} {path.parent.name:7s} {path.stem:30s} "
                  f"{len(times)/TARGET_FPS:6.1f}초  사용 가능 {valid.mean()*100:5.1f}%")
            n += 1
    print(f"\n완료: {n}개 파일 → {PROCESSED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
