"""영상 단위 교차 검증 (실험 비교용)

영상이 클래스당 6~8개뿐이라, 검증 영상 1~2개를 한 번만 떼어 보면 어떤 영상이 검증에
걸렸느냐에 따라 점수가 크게 흔들린다. 그래서 학습 영상을 n개 묶음으로 나눠 묶음마다
한 번씩 검증으로 쓰고(모든 영상이 정확히 한 번 검증됨), 그 결과를 합쳐서 비교한다.

출력: results/<exp>/cv_summary.json     분할별 점수, 평균 ± 표준편차
      results/<exp>/cv_confusion.png    모든 분할을 합친 혼동 행렬 (= 모든 영상)
      results/<exp>/cv_per_video.csv    영상별 정답률 → 어떤 영상에서 틀리는지 (실패 분석)
      results/cv_experiments.csv        실험마다 한 줄 → 보고서 실험 표의 '결과' 칸

실행 예:
  python scripts/run_cv.py --exp E1_baseline --feat raw --model mlp
  python scripts/run_cv.py --exp E3_motion --feat motion --smooth 5 --model mlp --standardize
"""
import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.common import CKPT, CLASSES, DATASET, RESULTS, load_json, save_json  # noqa: E402


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"실패: {' '.join(cmd)}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    # p2 옵션
    ap.add_argument("--feat", default="raw")
    ap.add_argument("--seq", type=int, default=30)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--max-per-video", type=int, default=0)
    # p3 옵션
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="모델 초기값 시드 (영상 분할은 고정)")
    ap.add_argument("--note", default="", help="실험 표에 남길 한 줄 메모 (진단·바꾼 것)")
    args = ap.parse_args()

    from p3_train import save_cm  # 혼동 행렬 그림 함수 재사용
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    all_y, all_p, per_video = [], [], defaultdict(lambda: [0, 0])
    fold_rows = []
    for k in range(args.n_folds):
        tag = f"{args.exp}__f{k}"
        p2 = ["scripts/p2_create_dataset.py", "--feat", args.feat, "--seq", str(args.seq),
              "--stride", str(args.stride), "--smooth", str(args.smooth),
              "--max-per-video", str(args.max_per_video), "--n-folds", str(args.n_folds),
              "--fold", str(k), "--tag", tag] + (["--mirror"] if args.mirror else [])
        run(p2)
        p3 = ["scripts/p3_train.py", "--data", tag, "--model", args.model, "--exp", tag,
              "--epochs", str(args.epochs), "--lr", str(args.lr), "--seed", str(args.seed),
              "--no-log", "--quiet"]
        p3 += (["--standardize"] if args.standardize else []) + (["--balance"] if args.balance else [])
        run(p3)
        y = np.load(DATASET / tag / "y_val.npy")
        p = np.load(RESULTS / tag / "val_pred.npy")
        idx = load_json(DATASET / tag / "index_val.json")
        meta = load_json(DATASET / tag / "meta.json")
        for (name, _, _), yt, yp in zip(idx, y, p):
            per_video[(CLASSES[yt], name)][0] += int(yt == yp)
            per_video[(CLASSES[yt], name)][1] += 1
        acc = accuracy_score(y, p)
        f1 = f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)
        fold_rows.append({"fold": k, "val_videos": meta["videos"]["val"], "acc": round(acc, 4),
                          "f1": round(f1, 4), "windows": len(y)})
        print(f"분할 {k}: 정확도 {acc:.3f} F1 {f1:.3f} | 검증 영상 {meta['videos']['val']}")
        all_y.append(y); all_p.append(p)
        ck = CKPT / f"{tag}.pth"
        if ck.exists():
            ck.unlink()   # 분할별 모델은 비교용이라 남기지 않음

    Y, P = np.concatenate(all_y), np.concatenate(all_p)
    out = RESULTS / args.exp
    out.mkdir(parents=True, exist_ok=True)
    f1s = [r["f1"] for r in fold_rows]
    accs = [r["acc"] for r in fold_rows]
    pooled_acc = accuracy_score(Y, P)
    pooled_f1 = f1_score(Y, P, average="macro", zero_division=0)
    cm = save_cm(Y, P, out / "cv_confusion.png",
                 f"{args.exp} · 교차 검증 {args.n_folds}분할 합침 (정확도 {pooled_acc:.2f}, F1 {pooled_f1:.2f})")
    report = classification_report(Y, P, labels=range(len(CLASSES)), target_names=CLASSES,
                                   digits=3, zero_division=0)
    (out / "cv_report.txt").write_text(report, encoding="utf-8")
    with open(out / "cv_per_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "video", "correct", "windows", "acc"])
        for (c, v), (ok, n) in sorted(per_video.items(), key=lambda x: x[1][0] / x[1][1]):
            w.writerow([c, v, ok, n, round(ok / n, 3)])
    summary = {"exp": args.exp, "args": vars(args), "folds": fold_rows,
               "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
               "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
               "pooled_acc": round(pooled_acc, 4), "pooled_f1": round(pooled_f1, 4), "confusion": cm}
    save_json(summary, out / "cv_summary.json")

    log = RESULTS / "cv_experiments.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["exp", "seed", "feat", "seq", "smooth", "mirror", "model", "standardize", "balance",
                        "f1_mean", "f1_std", "acc_mean", "pooled_f1", "hammer_recall", "shovel_recall",
                        "idle_recall", "note"])
        rec = [cm[i][i] / max(sum(cm[i]), 1) for i in range(len(CLASSES))]
        w.writerow([args.exp, args.seed, args.feat, args.seq, args.smooth, args.mirror, args.model,
                    args.standardize, args.balance, summary["f1_mean"], summary["f1_std"],
                    summary["acc_mean"], summary["pooled_f1"]] + [round(r, 3) for r in rec] + [args.note])
    print(f"\n{args.exp}: F1 {summary['f1_mean']:.3f} ± {summary['f1_std']:.3f} | "
          f"합친 정확도 {pooled_acc:.3f}\n{report}")
    worst = sorted(per_video.items(), key=lambda x: x[1][0] / x[1][1])[:5]
    print("가장 많이 틀린 영상:", [(f"{c}/{v}", round(ok / n, 2)) for (c, v), (ok, n) in worst])


if __name__ == "__main__":
    main()
