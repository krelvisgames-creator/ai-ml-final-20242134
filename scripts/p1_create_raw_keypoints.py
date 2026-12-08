"""p1: 영상 → MediaPipe 3D 키포인트 (.npz)

수업 제공 코드의 추출 방식(BlazePose world landmarks, y 뒤집기)을 그대로 쓰고,
다음 두 가지만 바꿨다.
  1) 유튜브 주소 대신 폴더에 넣어 둔 영상을 한 번에 처리한다.
  2) 영상의 초당 프레임 수(fps)를 .npz에 같이 저장한다. 영상마다 fps가 달라
     속도·가속도를 '초당'으로 계산하려면 이 값이 필요하다.

폴더 규칙 (영상은 레포에 올리지 않는다):
  data/raw_videos/train/<클래스>/*.mp4  →  data/raw_keypoints/<클래스>/*.npz
  data/raw_videos/test/<클래스>/*.mp4   →  data/test_keypoints/<클래스>/*.npz
  클래스: hammer, shovel, idle  (시험용 섞인 영상은 test/mixed)

실행:  python scripts/p1_create_raw_keypoints.py
       python scripts/p1_create_raw_keypoints.py --overwrite   (다시 뽑기)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_ROOT = ROOT / "data" / "raw_videos"
OUT = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints"}
EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def make_pose():
    import mediapipe as mp
    return mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False, min_detection_confidence=0.5,
        min_tracking_confidence=0.5)


def extract(video_path: Path, out_path: Path, pose):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append((idx, i, lm.x, -lm.y, lm.z, lm.visibility))
        idx += 1
        if idx % 300 == 0:
            print(f"    {idx}/{total} 프레임", flush=True)
    cap.release()
    data = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=data, fps=np.float64(fps), n_frames=np.int64(idx))
    found = len(np.unique(data[:, 0])) if len(data) else 0
    print(f"  저장 {out_path.relative_to(ROOT)} | fps {fps:.2f} | 검출 {found}/{idx} 프레임")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    jobs = []
    for split in ("train", "test"):
        for vid in sorted((VIDEO_ROOT / split).glob("*/*")):
            if vid.suffix.lower() in EXTS:
                out = OUT[split] / vid.parent.name / f"{vid.stem}.npz"
                if args.overwrite or not out.exists():
                    jobs.append((vid, out))
    if not jobs:
        print("새로 뽑을 영상이 없습니다. data/raw_videos/{train,test}/<클래스>/ 에 영상을 넣으세요.")
        return
    print(f"새로 뽑을 영상 {len(jobs)}개:", flush=True)
    for vid, _ in jobs:
        print(f"  - {vid.relative_to(VIDEO_ROOT)}", flush=True)
    print("미디어파이프 불러오는 중... (처음에 10~30초 걸림)", flush=True)
    pose = make_pose()
    print("불러오기 완료, 추출 시작", flush=True)
    for i, (vid, out) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {vid.relative_to(VIDEO_ROOT)}", flush=True)
        try:
            extract(vid, out, pose)
        except Exception as e:  # 한 영상이 실패해도 나머지는 계속
            print(f"  실패: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
