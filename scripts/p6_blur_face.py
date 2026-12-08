"""p6: 데모용 얼굴 모자이크 (개인정보 보호)

MediaPipe Pose가 찾은 얼굴 관절(코·눈·귀·입, 0~10번)의 화면 좌표로 머리 상자를 잡고
그 안을 모자이크한다. 휘두르는 중에 얼굴 검출기가 놓치는 장면도 관절 추적으로 따라간다.
사람을 못 찾은 프레임은 마지막 상자를 그대로 써서 얼굴이 드러나지 않게 한다.

결과는 data/raw_videos/blurred/<같은 이름>.mp4 (영상이라 레포에는 안 올라감).
이름이 같으므로 p4가 만든 타임라인을 그대로 p5 데모에 쓸 수 있다.

실행:
  python scripts/p6_blur_face.py data/raw_videos/test/hammer/여자_해머.mp4 data/raw_videos/test/hammer/남자_해머.mp4
"""
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw_videos" / "blurred"
FACE = list(range(11))          # 0 코, 1~6 눈, 7~8 귀, 9~10 입
BLOCK = 14                       # 모자이크 칸 수(가로)


def head_box(lm, W, H):
    """머리 상자. 크기는 보는 각도에 덜 흔들리는 몸통 길이(어깨 중점~골반 중점)로 정하고,
    옆모습에서 코·입이 튀어나오지 않게 얼굴 관절 범위 바깥으로 넉넉히 넓힌다."""
    P = lambda i: np.array([lm[i].x * W, lm[i].y * H])
    face = np.array([P(i) for i in FACE])
    torso = np.linalg.norm((P(11) + P(12)) / 2 - (P(23) + P(24)) / 2)
    shoulder = np.linalg.norm(P(11) - P(12))
    r = max(0.42 * torso, 0.6 * shoulder, 0.045 * H)      # 머리 반지름 정도
    x1, y1 = face.min(0); x2, y2 = face.max(0)
    return x1 - r, y1 - 1.1 * r, x2 + r, y2 + 0.8 * r


def pixelate(frame, box):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = frame[y1:y2, x1:x2]
    bw = BLOCK; bh = max(1, int(BLOCK * (y2 - y1) / (x2 - x1)))
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print("미디어파이프 불러오는 중...", flush=True)
    import mediapipe as mp
    OUT.mkdir(parents=True, exist_ok=True)
    for k, arg in enumerate(sys.argv[1:]):
        src = Path(arg)
        if not src.is_absolute():
            src = (Path.cwd() / src) if (Path.cwd() / src).exists() else (ROOT / src)
        if not src.exists():
            print(f"영상이 없습니다: {src}", flush=True)
            continue
        pose = mp.solutions.pose.Pose(model_complexity=1, min_detection_confidence=0.3,
                                      min_tracking_confidence=0.3)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            print(f"영상을 열 수 없습니다: {src}", flush=True)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W, H = int(cap.get(3)), int(cap.get(4))
        dst = OUT / f"{src.stem}.mp4"
        # 윈도우의 OpenCV는 한글 경로에 영상을 못 쓰는 경우가 있어, 영문 임시 경로에 쓴 뒤 옮긴다
        tmp = Path(tempfile.gettempdir()) / f"p6_blur_{k}.mp4"
        wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not wr.isOpened():
            print(f"결과 영상을 만들 수 없습니다: {tmp}", flush=True)
            continue
        print(f"[{k + 1}] {src.name} 처리 중 ({W}x{H}, {fps:.0f}fps)", flush=True)
        last, miss, n = None, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                box = head_box(res.pose_landmarks.landmark, W, H)
                # 갑자기 튀는 상자는 앞 상자와 섞어서 흔들림을 줄인다
                last = box if last is None else tuple(0.8 * b + 0.2 * l for b, l in zip(box, last))
            else:
                miss += 1
            if last is not None:
                pixelate(frame, last)
            wr.write(frame)
            n += 1
            if n % 300 == 0:
                print(f"    {n} 프레임", flush=True)
        cap.release(); wr.release(); pose.close()
        shutil.move(str(tmp), str(dst))
        print(f"저장 {dst.relative_to(ROOT)} | {n} 프레임 | 사람 못 찾은 프레임 {miss}", flush=True)


if __name__ == "__main__":
    main()
