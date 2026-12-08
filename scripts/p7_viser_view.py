"""p7: viser로 3D 뼈대와 예측을 브라우저에서 돌려 보기

모델이 실제로 보는 입력(MediaPipe 3D 관절 33개)을 3D로 띄우고, 프레임마다
p4가 만든 예측 · 확신도 · 정답을 함께 보여 준다. 마우스로 시점을 돌릴 수 있다.
  - 뼈대 색: 지금 예측 (주황 해머질 · 파랑 삽질 · 회색 대기, 틀리면 빨강 테두리 대신 빨간 머리)
  - 노랑 선: 최근 1초(30프레임) 손목 궤적 = 모델이 한 번에 보는 입력 창

준비: p1_2(처리된 키포인트), p4(타임라인)를 먼저 실행
실행: python scripts/p7_viser_view.py --exp final_E8 --name 여자_해머
      → 터미널에 나온 주소(보통 http://localhost:8080)를 브라우저로 연다
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import CLASS_KO, RESULTS  # noqa: E402

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
         (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20), (0, 7), (0, 8), (9, 10)]
COL = {"hammer": (232, 116, 59), "shovel": (59, 142, 232), "idle": (154, 165, 177), "": (200, 200, 200)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="final_E8")
    ap.add_argument("--name", required=True, help="영상 이름(확장자 없이), 예: 여자_해머")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    hits = sorted((ROOT / "data" / "processed").glob(f"*/*/{args.name}.npz"))
    if not hits:
        raise SystemExit(f"data/processed 에 {args.name}.npz 가 없습니다. p1_2 를 먼저 실행하세요.")
    z = np.load(hits[0])
    times, motion, valid = z["times"], z["motion"], z["valid"]
    tl = RESULTS / args.exp / "predict" / f"{args.name}_timeline.csv"
    if not tl.exists():
        raise SystemExit(f"타임라인이 없습니다: {tl}\np4_predict.py --exp {args.exp} 를 먼저 실행하세요.")
    with open(tl, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t_tl = np.array([float(r["time_s"]) for r in rows])

    import viser
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+y")
    server.scene.add_grid("/바닥", width=2.0, height=2.0, plane="xz", cell_size=0.25,
                          position=(0.0, float(np.nanmin(motion[..., 1])) - 0.02, 0.0))

    n = len(times)
    gui_play = server.gui.add_checkbox("재생", initial_value=True)
    gui_speed = server.gui.add_slider("속도", min=0.25, max=2.0, step=0.25, initial_value=1.0)
    gui_frame = server.gui.add_slider("프레임", min=0, max=n - 1, step=1, initial_value=0)
    gui_info = server.gui.add_markdown("")

    def draw(k):
        r = rows[int(np.clip(np.searchsorted(t_tl, times[k]), 0, len(rows) - 1))]
        pred, true, conf = r["pred"], r["true"], r["conf"]
        wrong = bool(pred and true and pred != true)
        info = f"**{times[k]:5.1f}초** · 예측 **{CLASS_KO.get(pred, '-')}**"
        if conf:
            info += f" ({float(conf) * 100:.0f}%)"
        if true:
            info += f" · 정답 {CLASS_KO.get(true, '-')}" + (" · ❌ 오답" if wrong else " · ✅")
        gui_info.content = info
        if not valid[k]:
            return
        P = motion[k].astype(np.float32)
        col = np.array(COL.get(pred, COL[""]), np.uint8)
        segs = np.stack([np.stack([P[a], P[b]]) for a, b in BONES]
                        + [np.stack([(P[11] + P[12]) / 2, P[0]])])
        server.scene.add_line_segments("/뼈대", segs, np.tile(col, (len(segs), 2, 1)), thickness=0.02)
        head = np.array([230, 40, 40] if wrong else [245, 245, 245], np.uint8)
        server.scene.add_point_cloud("/관절", P, np.tile(head, (33, 1)), point_size=0.03, point_shape="circle")
        lo = max(0, k - 29)
        for j, c in ((15, (255, 214, 90)), (16, (255, 160, 90))):
            tr = motion[lo:k + 1, j].astype(np.float32)
            if len(tr) > 1:
                s = np.stack([tr[:-1], tr[1:]], 1)
                server.scene.add_line_segments(f"/손목궤적{j}", s, np.tile(np.array(c, np.uint8), (len(s), 2, 1)),
                                               thickness=0.01)

    print(f"브라우저로 http://localhost:{args.port} 를 여세요 (끝내려면 Ctrl+C)")
    k = 0
    while True:
        if gui_play.value:
            k = (k + 1) % n
            gui_frame.value = k
        else:
            k = int(gui_frame.value)
        draw(k)
        time.sleep(1 / 30 / gui_speed.value)


if __name__ == "__main__":
    main()
