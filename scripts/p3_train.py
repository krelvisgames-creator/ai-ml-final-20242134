"""p3: 분류기 학습 + 검증·시험 평가 (혼동 행렬, 클래스별 점수 자동 저장)

수업 베이스라인(p3_train_mlp.py)과 같은 학습 루프를 쓰되, 아래를 옵션으로 열어 두었다.
  --model mlp|gru|tcn    mlp = 제공 베이스라인 구조 그대로
  --standardize          학습 데이터 평균·표준편차로 입력을 맞춤
  --balance              클래스별 창 수가 다를 때 손실에 가중치
  --select f1|acc        최고 모델을 고르는 기준 (기본: 검증 macro F1)

결과: results/<exp>/  (config.json, history.csv, val·test 혼동 행렬 그림, 리포트, metrics.json)
      results/experiments.csv 에 한 줄씩 누적 → 보고서 실험 표의 '결과' 칸
      checkpoints/<exp>.pth

실행 예:
  python scripts/p3_train.py --data baseline --model mlp --exp E1_baseline
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.common import CKPT, CLASS_KO, CLASSES, DATASET, RESULTS, build_model, load_json, save_json, setup_plot  # noqa: E402


def evaluate(model, X, y, device, bs=256):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(device)
            probs.append(torch.softmax(model(xb), 1).cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros((0, len(CLASSES)))
    return p


def scores(y, pred):
    from sklearn.metrics import accuracy_score, f1_score
    if len(y) == 0:
        return float("nan"), float("nan")
    # macro F1은 정답에 실제로 있는 클래스만 평균 (시험 영상에 없는 클래스가 0점으로 끌어내리지 않게)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)


def save_cm(y, pred, path, title):
    from sklearn.metrics import confusion_matrix
    plt = setup_plot()
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    names = [CLASS_KO[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks(range(len(CLASSES)), names); ax.set_yticks(range(len(CLASSES)), names)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm.tolist()


def report(y, pred):
    from sklearn.metrics import classification_report
    return classification_report(y, pred, labels=range(len(CLASSES)),
                                 target_names=CLASSES, digits=3, zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="p2 --tag 로 만든 데이터셋 폴더 이름")
    ap.add_argument("--model", default="mlp", choices=["mlp", "gru", "tcn"])
    ap.add_argument("--exp", required=True, help="실험 이름 (예: E1_baseline)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--select", default="f1", choices=["f1", "acc"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-log", action="store_true", help="experiments.csv에 안 적음 (교차 검증의 각 분할용)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = DATASET / args.data
    X_tr, y_tr = np.load(d / "X_train.npy"), np.load(d / "y_train.npy")
    X_va, y_va = np.load(d / "X_val.npy"), np.load(d / "y_val.npy")
    has_test = (d / "X_test.npy").exists()
    X_te = np.load(d / "X_test.npy") if has_test else None
    y_te = np.load(d / "y_test.npy") if has_test else None
    meta = load_json(d / "meta.json")
    seq_len, feat_dim = X_tr.shape[1], X_tr.shape[2]

    mean = X_tr.reshape(-1, feat_dim).mean(0) if args.standardize else np.zeros(feat_dim, np.float32)
    std = X_tr.reshape(-1, feat_dim).std(0) + 1e-6 if args.standardize else np.ones(feat_dim, np.float32)
    norm = lambda X: ((X - mean) / std).astype(np.float32)  # noqa: E731
    X_tr, X_va = norm(X_tr), norm(X_va)
    if has_test:
        X_te = norm(X_te)

    model = build_model(args.model, seq_len, feat_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(np.float32)
    weight = None
    if args.balance:
        weight = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), device=device)
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                        batch_size=args.batch, shuffle=True)

    out = RESULTS / args.exp
    out.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT / f"{args.exp}.pth"
    CKPT.mkdir(parents=True, exist_ok=True)
    hist, best, best_ep = [], -1.0, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl, tc = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); logits = model(xb); loss = crit(logits, yb)
            loss.backward(); opt.step()
            tl += loss.item() * len(yb); tc += (logits.argmax(1) == yb).sum().item()
        pv = evaluate(model, X_va, y_va, device)
        va_acc, va_f1 = scores(y_va, pv.argmax(1))
        hist.append({"epoch": ep, "train_loss": tl / len(y_tr), "train_acc": tc / len(y_tr),
                     "val_acc": va_acc, "val_f1": va_f1})
        crit_val = va_f1 if args.select == "f1" else va_acc
        if crit_val > best:
            best, best_ep = crit_val, ep
            torch.save({"state": model.state_dict(), "model": args.model, "seq": seq_len,
                        "feat_dim": feat_dim, "feat": meta["args"]["feat"],
                        "smooth": meta["args"]["smooth"], "mean": mean, "std": std,
                        "classes": CLASSES}, ckpt)
        if not args.quiet:
            print(f"{ep:02d}/{args.epochs} 학습 손실 {tl/len(y_tr):.4f} 정확도 {tc/len(y_tr):.3f} | "
                  f"검증 정확도 {va_acc:.3f} F1 {va_f1:.3f}")

    # ---- 최고 모델로 평가
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["state"])
    res = {"exp": args.exp, "data": args.data, "model": args.model, "feat": meta["args"]["feat"],
           "seq": seq_len, "smooth": meta["args"]["smooth"], "mirror": meta["args"]["mirror"],
           "standardize": args.standardize, "balance": args.balance, "best_epoch": best_ep,
           "params": n_params, "input_shape": f"(N, {seq_len}, {feat_dim})",
           "train_windows": meta["windows"].get("train"), "videos": meta.get("videos_per_class"),
           "train_time_s": round(time.time() - t0, 1)}
    for split, X, y in (("val", X_va, y_va), ("test", X_te, y_te)):
        if X is None or len(X) == 0:
            continue
        pred = evaluate(model, X, y, device).argmax(1)
        acc, f1 = scores(y, pred)
        res[f"{split}_acc"], res[f"{split}_f1"] = round(acc, 4), round(f1, 4)
        res[f"{split}_cm"] = save_cm(y, pred, out / f"{split}_confusion.png",
                                     f"{args.exp} · {'검증' if split == 'val' else '시험'} "
                                     f"(정확도 {acc:.2f}, F1 {f1:.2f})")
        (out / f"{split}_report.txt").write_text(report(y, pred), encoding="utf-8")
        np.save(out / f"{split}_pred.npy", pred)
    save_json(vars(args), out / "config.json")
    save_json(res, out / "metrics.json")
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)

    if args.no_log:
        print(f"최고 에폭 {best_ep} | 검증 정확도 {res.get('val_acc')} F1 {res.get('val_f1')}")
        return
    summary = RESULTS / "experiments.csv"
    cols = ["exp", "data", "model", "feat", "seq", "smooth", "mirror", "standardize", "balance",
            "best_epoch", "params", "val_acc", "val_f1", "test_acc", "test_f1"]
    new = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(res)
    print(f"\n최고 에폭 {best_ep} | 검증 정확도 {res.get('val_acc')} F1 {res.get('val_f1')} | "
          f"시험 정확도 {res.get('test_acc')} F1 {res.get('test_f1')}\n결과: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
