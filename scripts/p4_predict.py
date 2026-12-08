"""p4: 처음 보는 시험 영상에 예측 → 프레임별 타임라인 + 작업률

창을 촘촘히(기본 5프레임 간격) 밀며 예측하고, 겹치는 창들의 확률을 평균해 프레임마다
라벨과 확신도를 정한다. 정답 구간(labels.csv 또는 폴더 이름)이 있으면 비교한다.

상태 유지 규칙(--hold, 기본 2초): 예측이 바뀌어도 새 동작이 2초 이상 이어져야 상태를 바꾼다.
  작업 중 잠깐 멈추거나 한두 번 다르게 보인 순간은 앞의 상태로 이어 붙인다.
  라벨도 같은 기준이다: 작업 중 2초 미만 멈춤은 작업, 2초 이상 작업 동작이 없으면 대기.
  규칙을 적용하기 전 예측은 timeline.csv의 raw_pred 열과 summary.json의 frame_acc_raw에 남긴다.

작업률 = (해머질 + 삽질로 판정된 시간) / (사람이 검출된 전체 시간)

출력: results/<exp>/predict/<영상>_timeline.csv   (p5 데모 영상이 읽는 파일)
      results/<exp>/predict/<영상>_timeline.png   (보고서용 그림: 정답 줄 / 예측 줄 / 확신도)
      results/<exp>/predict/summary.json          (영상별 정확도·작업률)

실행 예:
  python scripts/p4_predict.py --exp E3_motion_gru              (시험 영상 전부)
  python scripts/p4_predict.py --exp E3_motion_gru --file mixed/my_long_take
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import (CKPT, CLASS_KO, CLASSES, PROCESSED, RESULTS, TARGET_FPS,  # noqa: E402
                          build_model, frame_labels, make_features, read_labels_csv, save_json,
                          setup_plot, smooth)

WORK = [CLASSES.index("hammer"), CLASSES.index("shovel")]
COLORS = {"hammer": "#E8743B", "shovel": "#3B8EE8", "idle": "#9AA5B1", None: "#FFFFFF"}


def predict_video(path, ck, model, device, stride):
    z = np.load(path)
    times, motion, valid = z["times"], z["motion"].astype(np.float64), z["valid"]
    feats = make_features(smooth(motion, ck["smooth"]), ck["feat"], TARGET_FPS)
    feats = ((feats - ck["mean"]) / ck["std"]).astype(np.float32)
    T, L = len(times), ck["seq"]
    acc = np.zeros((T, len(CLASSES))); cnt = np.zeros(T)
    starts = list(range(0, max(T - L + 1, 0), stride))
    if starts and starts[-1] != T - L:
        starts.append(T - L)
    with torch.no_grad():
        for i in range(0, len(starts), 256):
            batch = np.stack([feats[s:s + L] for s in starts[i:i + 256]])
            p = torch.softmax(model(torch.from_numpy(batch).to(device)), 1).cpu().numpy()
            for s, pr in zip(starts[i:i + 256], p):
                if valid[s:s + L].all():
                    acc[s:s + L] += pr; cnt[s:s + L] += 1
    ok = cnt > 0
    prob = np.where(ok[:, None], acc / np.maximum(cnt, 1)[:, None], np.nan)
    pred = np.where(ok, np.nan_to_num(prob).argmax(1), -1)
    conf = np.where(ok, np.nanmax(np.nan_to_num(prob, nan=0), axis=1), np.nan)
    return times, pred, conf, prob, ok


def hold_state(pred, min_len):
    """새 클래스가 min_len 프레임 이상 이어질 때만 상태를 바꾼다(짧은 구간은 앞 상태로 채움).
    사람이 검출되지 않은 프레임(-1)은 그대로 두고 건너뛴다."""
    out = pred.copy()
    idx = np.where(pred >= 0)[0]
    if min_len <= 1 or len(idx) == 0:
        return out
    v = pred[idx]
    cut = np.where(np.diff(v) != 0)[0] + 1
    runs = list(zip(np.r_[0, cut], np.r_[cut, len(v)]))
    long_runs = [v[a] for a, b in runs if b - a >= min_len]
    if not long_runs:
        return out
    state = long_runs[0]              # 맨 앞이 짧으면 처음 나오는 긴 상태로 시작
    for a, b in runs:
        if b - a >= min_len:
            state = v[a]
        out[idx[a:b]] = state
    return out


def plot_timeline(times, true, pred, conf, path, title):
    plt = setup_plot()
    fig, axes = plt.subplots(3, 1, figsize=(11, 3.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1.4]})
    for ax, lab, name in ((axes[0], true, "정답"), (axes[1], pred, "예측")):
        for k, c in enumerate(CLASSES):
            m = lab == k
            ax.fill_between(times, 0, 1, where=m, color=COLORS[c], step="mid", label=CLASS_KO[c])
        if name == "예측":
            wrong = (true >= 0) & (pred >= 0) & (true != pred)
            ax.fill_between(times, 0, 0.18, where=wrong, color="red", step="mid", label="오답")
        ax.set_yticks([]); ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[2].plot(times, conf, color="#333", lw=1)
    axes[2].set_ylim(0, 1.02); axes[2].set_ylabel("확신도", rotation=0, ha="right", va="center")
    axes[2].set_xlabel("시간 (초)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--file", default=None, help="test 아래 '클래스/이름' (없으면 전부)")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--hold", type=float, default=2.0,
                    help="상태 유지 규칙: 새 동작이 이 초 이상 이어져야 상태 변경 (0이면 끔)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT / f"{args.exp}.pth", map_location=device, weights_only=False)
    model = build_model(ck["model"], ck["seq"], ck["feat_dim"]).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    segs = read_labels_csv()

    files = ([PROCESSED / "test" / f"{args.file}.npz"] if args.file
             else sorted((PROCESSED / "test").glob("*/*.npz")))
    out = RESULTS / args.exp / "predict"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in files:
        sg = segs.get(path.stem) or []
        if sg and all(c == "exclude" for _, _, c in sg) and any(e == float("inf") for _, e, _ in sg):
            print(f"건너뜀(labels.csv에서 제외): {path.parent.name}/{path.stem}")
            continue
        times, raw, conf, prob, ok = predict_video(path, ck, model, device, args.stride)
        pred = hold_state(raw, int(round(args.hold * TARGET_FPS)))
        true = frame_labels(times, segs.get(path.stem), path.parent.name)
        with open(out / f"{path.stem}_timeline.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "pred", "conf", "true"] + [f"p_{c}" for c in CLASSES] + ["raw_pred"])
            for i, t in enumerate(times):
                w.writerow([f"{t:.3f}", CLASSES[pred[i]] if pred[i] >= 0 else "",
                            "" if np.isnan(conf[i]) else f"{conf[i]:.3f}",
                            CLASSES[true[i]] if true[i] >= 0 else ""]
                           + ["" if np.isnan(prob[i, k]) else f"{prob[i, k]:.3f}" for k in range(len(CLASSES))]
                           + [CLASSES[raw[i]] if raw[i] >= 0 else ""])
        both = (true >= 0) & (pred >= 0)
        acc = float((true[both] == pred[both]).mean()) if both.any() else None
        acc_raw = float((true[both] == raw[both]).mean()) if both.any() else None
        work_pred = float(np.isin(pred[ok], WORK).mean()) if ok.any() else None
        lab_ok = ok & (true >= 0)
        work_true = float(np.isin(true[lab_ok], WORK).mean()) if lab_ok.any() else None
        summary[path.stem] = {"folder": path.parent.name, "seconds": round(len(times) / TARGET_FPS, 1),
                              "frame_acc": None if acc is None else round(acc, 3),
                              "frame_acc_raw": None if acc_raw is None else round(acc_raw, 3),
                              "hold_s": args.hold,
                              "work_ratio_pred": None if work_pred is None else round(work_pred, 3),
                              "work_ratio_true": None if work_true is None else round(work_true, 3)}
        title = (f"{path.parent.name}/{path.stem} · 프레임 정확도 {acc:.2f}" if acc is not None
                 else f"{path.parent.name}/{path.stem}")
        if work_pred is not None and work_true is not None:
            title += f" · 작업률 예측 {work_pred*100:.0f}% / 정답 {work_true*100:.0f}%"
        plot_timeline(times, true, pred, conf, out / f"{path.stem}_timeline.png", title)
        print(f"{path.parent.name}/{path.stem}: {summary[path.stem]}")
    save_json(summary, out / "summary.json")
    print(f"\n저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
