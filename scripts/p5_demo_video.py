"""p5: 데모 영상 만들기 — 시험 영상 위에 예측 결과를 그린다

화면 구성
  - 왼쪽 위: 지금 판정(해머질/삽질/대기), 확신도 막대, 정답이 있으면 정답
  - 틀린 순간: 화면 테두리가 빨갛게 바뀌고 '오답' 표시  → "모델이 틀린 순간이 보이는가"
  - 아래: 영상 전체의 예측 타임라인(정답 줄 포함)과 지금 위치, 누적 작업률
  - 오른쪽: 모델이 실제로 보는 입력 = MediaPipe 3D 관절 33개(뼈대)와 최근 1초(모델 입력 창)의 손목 궤적.
    뼈대 색은 지금 판정 클래스 색. data/processed/ 의 키포인트를 쓰므로 p1_2를 먼저 돌려야 한다(--no-skeleton 으로 끔).

입력: 원본 영상 + p4가 만든 results/<exp>/predict/<이름>_timeline.csv
출력: results/<exp>/demo/<이름>_demo.mp4  (E-class 제출용, 레포에는 올리지 않음)

실행 예:
  python scripts/p5_demo_video.py --exp E3_motion_gru --video data/raw_videos/test/mixed/my_take.mp4
  여러 영상을 이어 붙이려면 --video를 여러 번 주고 --out 으로 파일 이름을 정한다.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import CLASS_KO, RESULTS  # noqa: E402

COL = {"hammer": (232, 116, 59), "shovel": (59, 142, 232), "idle": (154, 165, 177), "": (60, 60, 60)}
WORK = {"hammer", "shovel"}
FONT_CANDIDATES = ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                   "/System/Library/Fonts/AppleSDGothicNeo.ttc"]


def font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def read_timeline(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["time_s"]) for r in rows])
    pred = [r["pred"] for r in rows]
    true = [r["true"] for r in rows]
    conf = np.array([float(r["conf"]) if r["conf"] else np.nan for r in rows])
    return t, pred, true, conf


def timeline_strip(labels, width, height):
    """라벨 목록 → 가로 띠 이미지 (RGB 배열)."""
    n = len(labels)
    strip = np.zeros((height, width, 3), np.uint8)
    for x in range(width):
        strip[:, x] = COL.get(labels[min(n - 1, int(x / width * n))], COL[""])
    return strip


# MediaPipe Pose 뼈대 연결
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
         (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20), (0, 7), (0, 8), (9, 10)]
PANEL_W = 420


def load_skeleton(video):
    """영상 이름과 같은 처리된 키포인트(data/processed/*/*/<이름>.npz)를 찾는다."""
    hits = sorted((ROOT / "data" / "processed").glob(f"*/*/{video.stem}.npz"))
    if not hits:
        return None
    z = np.load(hits[0])
    return z["times"], z["motion"], z["valid"]


def project(P, yaw=np.deg2rad(35), pitch=np.deg2rad(12)):
    """세계 좌표(미터, y 위) → 비스듬히 본 2D 좌표. x 오른쪽, y 위."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    xr = x * np.cos(yaw) + z * np.sin(yaw)
    zr = -x * np.sin(yaw) + z * np.cos(yaw)
    yr = y * np.cos(pitch) - zr * np.sin(pitch)
    return np.stack([xr, yr], -1)


def skeleton_panel(sk, now, pred, ph, fonts):
    """오른쪽 뼈대 패널 (RGB 배열)."""
    panel = Image.new("RGB", (PANEL_W, ph), (24, 27, 32))
    d = ImageDraw.Draw(panel)
    f_mid, f_small = fonts
    d.text((18, 14), "모델이 보는 입력", font=f_mid, fill=(235, 235, 235))
    d.text((18, 44), "MediaPipe 3D 관절 33개 · 비스듬히 본 모습", font=f_small, fill=(160, 168, 178))
    cx, cy, sc = PANEL_W // 2, int(ph * 0.52), ph * 0.30
    # 바닥 격자
    g = np.array([[gx, -0.85, gz] for gx in np.linspace(-0.8, 0.8, 5) for gz in (-0.8, 0.8)])
    for a in range(0, len(g), 2):
        q = project(g[a:a + 2]); d.line([(cx + q[0, 0] * sc, cy - q[0, 1] * sc), (cx + q[1, 0] * sc, cy - q[1, 1] * sc)], fill=(48, 53, 60), width=1)
    g = np.array([[gx, -0.85, gz] for gz in np.linspace(-0.8, 0.8, 5) for gx in (-0.8, 0.8)])
    for a in range(0, len(g), 2):
        q = project(g[a:a + 2]); d.line([(cx + q[0, 0] * sc, cy - q[0, 1] * sc), (cx + q[1, 0] * sc, cy - q[1, 1] * sc)], fill=(48, 53, 60), width=1)
    times, motion, valid = sk
    k = int(np.clip(np.searchsorted(times, now), 0, len(times) - 1))
    if now > times[-1] + 0.05 or not valid[k]:
        d.text((PANEL_W // 2, cy), "관절 검출 안 됨", font=f_mid, fill=(200, 200, 200), anchor="mm")
        return np.array(panel)
    col = COL.get(pred, COL[""]) if pred else (200, 200, 200)
    # 최근 1초(30프레임) 손목 궤적 = 모델 입력 창
    lo = max(0, k - 29)
    for j, c in ((15, (255, 214, 90)), (16, (255, 160, 90))):
        tr = project(motion[lo:k + 1, j])
        pts = [(cx + p[0] * sc, cy - p[1] * sc) for p in tr]
        for a in range(1, len(pts)):
            alpha = a / len(pts)
            cc = tuple(int(24 + (v - 24) * alpha) for v in c)
            d.line([pts[a - 1], pts[a]], fill=cc, width=3)
    P = project(motion[k])
    xy = [(cx + p[0] * sc, cy - p[1] * sc) for p in P]
    for a, b in BONES:
        d.line([xy[a], xy[b]], fill=col, width=5)
    neck = ((xy[11][0] + xy[12][0]) / 2, (xy[11][1] + xy[12][1]) / 2)
    d.line([neck, xy[0]], fill=col, width=5)          # 목(어깨 중점 → 코)
    for j in range(33):
        r = 4 if j in (0, 11, 12, 15, 16, 23, 24, 27, 28) else 2
        d.ellipse([xy[j][0] - r, xy[j][1] - r, xy[j][0] + r, xy[j][1] + r], fill=(245, 245, 245))
    d.text((18, ph - 52), "노랑 선: 최근 1초 손목 궤적 (모델이 한 번에 보는 길이)", font=f_small, fill=(255, 214, 90))
    d.text((18, ph - 28), "뼈대 색: 지금 판정 (주황 해머질 · 파랑 삽질 · 회색 대기)", font=f_small, fill=(180, 186, 194))
    return np.array(panel)


def render(video, tl_csv, writer_holder, out_path, title=None, skeleton=True):
    t, pred, true, conf = read_timeline(tl_csv)
    sk = load_skeleton(video) if skeleton else None
    if skeleton and sk is None:
        print(f"  (뼈대 없음: data/processed 에서 {video.stem}.npz 를 못 찾음 → p1_2 먼저 실행)")
    has_true = any(true)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    # 세로 영상(쇼츠)은 그대로 두고, 아래 정보 띠만 붙인다
    scale = 720 / H if H > 720 else 1.0
    w, h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    bar_h = 110 if has_true else 80
    canvas_w, canvas_h = max(w, 640) + (PANEL_W if skeleton else 0), h + bar_h
    if writer_holder[0] is None:
        writer_holder[0] = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                           fps, (canvas_w, canvas_h))
        writer_holder[1] = (canvas_w, canvas_h)
    cw, ch = writer_holder[1]
    # 이어 붙이는 두 번째 영상부터는 첫 영상 화면 크기 안에 맞춘다
    vid_w = cw - (PANEL_W if skeleton else 0)   # 영상이 들어갈 왼쪽 폭
    fit = min(vid_w / w, (ch - bar_h) / h, 1.0)
    w, h = int(w * fit) // 2 * 2, int(h * fit) // 2 * 2
    h_area = ch - bar_h
    strip_w = cw - 40
    pred_strip = timeline_strip(pred, strip_w, 18)
    true_strip = timeline_strip(true, strip_w, 18) if has_true else None
    f_big, f_mid, f_small = font(34), font(22), font(16)
    work_seen = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = i / fps
        k = int(np.clip(np.searchsorted(t, now), 0, len(t) - 1))
        in_range = t[0] - 0.05 <= now <= t[-1] + 0.05
        p = pred[k] if in_range else ""
        g = true[k] if in_range else ""
        c = conf[k] if in_range else np.nan
        wrong = bool(p and g and p != g)
        if p:
            work_seen.append(p in WORK)

        frame = cv2.resize(frame, (w, h))
        canvas = np.full((ch, cw, 3), 18, np.uint8)
        x0 = (vid_w - w) // 2
        y0 = (h_area - h) // 2
        canvas[y0:y0 + h, x0:x0 + w] = frame
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")

        # 판정 상자
        d.rounded_rectangle([12, 12, 300, 128 if has_true else 100], 10, fill=(0, 0, 0, 150))
        if p:
            d.text((26, 18), CLASS_KO[p], font=f_big, fill=COL[p] + (255,))
            d.text((180, 30), f"{c*100:4.0f}%", font=f_mid, fill=(255, 255, 255, 255))
            d.rectangle([26, 70, 286, 82], fill=(255, 255, 255, 60))
            d.rectangle([26, 70, 26 + int(260 * np.nan_to_num(c)), 82], fill=COL[p] + (255,))
        else:
            d.text((26, 26), "검출 안 됨", font=f_mid, fill=(200, 200, 200, 255))
        if has_true and g:
            d.text((26, 92), f"정답 {CLASS_KO[g]}", font=f_small, fill=(230, 230, 230, 255))
        if wrong:
            d.rectangle([2, 2, vid_w - 3, h_area - 3], outline=(230, 40, 40, 255), width=8)
            d.rounded_rectangle([vid_w - 130, 14, vid_w - 14, 58], 8, fill=(230, 40, 40, 230))
            d.text((vid_w - 112, 18), "오답", font=f_mid, fill=(255, 255, 255, 255))
        if title:
            d.text((vid_w - 14, h_area - 30), title, font=f_small, fill=(255, 255, 255, 200), anchor="ra")
        if sk is not None:
            img.paste(Image.fromarray(skeleton_panel(sk, now, p, h_area, (f_mid, f_small))), (vid_w, 0))

        # 아래 정보 띠
        y = h_area + 12
        rate = (100 * np.mean(work_seen)) if work_seen else 0.0
        d.text((20, y), "예측", font=f_small, fill=(220, 220, 220, 255))
        d.text((cw - 20, y), f"누적 작업률 {rate:4.0f}%", font=f_small, fill=(255, 255, 255, 255), anchor="ra")
        img_np = np.array(img)
        img_np[y + 22:y + 40, 20:20 + strip_w] = pred_strip
        if has_true:
            img_np[y + 66:y + 84, 20:20 + strip_w] = true_strip
        img = Image.fromarray(img_np); d = ImageDraw.Draw(img)
        if has_true:
            d.text((20, y + 44), "정답", font=f_small, fill=(220, 220, 220))
        if in_range:
            px = 20 + int((now - t[0]) / max(t[-1] - t[0], 1e-6) * strip_w)
            d.line([px, y + 18, px, y + (88 if has_true else 44)], fill=(255, 255, 255), width=3)
        writer_holder[0].write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        i += 1
    cap.release()
    print(f"  {video.name}: {i} 프레임")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--video", required=True, action="append", help="원본 영상 경로 (여러 번 가능)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-skeleton", action="store_true", help="오른쪽 뼈대 패널 끄기")
    ap.add_argument("--name", action="append", default=None,
                    help="화면 구석에 띄울 이름 (--video 순서대로, 없으면 파일 이름)")
    args = ap.parse_args()
    out_dir = RESULTS / args.exp / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = [Path(v) for v in args.video]
    out = out_dir / (args.out or f"{videos[0].stem}_demo.mp4")
    holder = [None, None]
    names = args.name or []
    for n, v in enumerate(videos):
        tl = RESULTS / args.exp / "predict" / f"{v.stem}_timeline.csv"
        if not tl.exists():
            raise SystemExit(f"타임라인이 없습니다: {tl}\n먼저 p4_predict.py --exp {args.exp} 를 실행하세요.")
        render(v, tl, holder, out, title=names[n] if n < len(names) else v.stem,
               skeleton=not args.no_skeleton)
    holder[0].release()
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
