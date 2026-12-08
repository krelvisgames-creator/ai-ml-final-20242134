"""공통 함수: 키포인트 읽기, 리샘플링, 특징 만들기, 라벨 구간, 모델 정의.

p1_2 ~ p5 스크립트가 모두 이 파일을 불러 쓴다. 학습과 예측이 같은 전처리를
거치도록 한곳에 모아 두었다.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_KP = DATA / "raw_keypoints"        # 학습·검증용 (클래스별 폴더)
TEST_KP = DATA / "test_keypoints"      # 시험용 (클래스별 폴더 + mixed)
PROCESSED = DATA / "processed"         # p1_2 결과
DATASET = DATA / "dataset"             # p2 결과
LABELS_CSV = DATA / "labels.csv"       # 구간 라벨
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

CLASSES = ["hammer", "shovel", "idle"]          # 클래스 순서 고정
CLASS_KO = {"hammer": "해머질", "shovel": "삽질", "idle": "대기"}
TARGET_FPS = 30.0

# BlazePose 관절 번호
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
# 좌우 바꾸기(왼손잡이 보강용)
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
                (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
                (27, 28), (29, 30), (31, 32)]


# ---------------------------------------------------------------- 읽기
def load_npz(path: Path):
    """p1 결과 .npz → (frame_idx[T], motion[T,33,3], fps).

    수업 원본 형식(data: frame, landmark, x, y, z, visibility)을 그대로 읽는다.
    fps가 저장되어 있지 않은 예전 파일은 labels.csv의 fps 열, 없으면 30으로 본다.
    """
    z = np.load(path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float64)
    fps = float(z["fps"]) if "fps" in z.files else None
    frames = data[:, 0].astype(int)
    lm = data[:, 1].astype(int)
    uniq = np.unique(frames)
    motion = np.full((len(uniq), 33, 3), np.nan)
    pos = np.searchsorted(uniq, frames)
    motion[pos, lm] = data[:, 2:5]
    return uniq, motion, fps


def resample(frame_idx, motion, fps, target_fps=TARGET_FPS, max_gap_s=0.5):
    """검출이 빠진 프레임을 메우고 초당 프레임 수를 target_fps로 맞춘다.

    반환: times[T'](초), motion[T',33,3], valid[T'] (긴 공백 구간은 False)
    """
    t_src = frame_idx / fps
    t_new = np.arange(t_src[0], t_src[-1] + 1e-9, 1.0 / target_fps)
    out = np.empty((len(t_new), 33, 3))
    flat = motion.reshape(len(motion), -1)
    for k in range(flat.shape[1]):
        out.reshape(len(t_new), -1)[:, k] = np.interp(t_new, t_src, flat[:, k])
    # 원본에서 max_gap_s보다 길게 비어 있던 구간은 쓰지 않는다
    nearest = _nearest_gap(t_new, t_src)
    valid = nearest <= max_gap_s / 2
    return t_new, out, valid


def _nearest_gap(t_new, t_src):
    if len(t_src) == 1:
        return np.abs(t_new - t_src[0])
    idx = np.clip(np.searchsorted(t_src, t_new), 1, len(t_src) - 1)
    return np.minimum(np.abs(t_new - t_src[idx - 1]), np.abs(t_src[idx] - t_new))


def smooth(motion, win=5):
    """이동 평균으로 떨림을 줄인다 (win 프레임, 홀수)."""
    if win <= 1:
        return motion
    pad = win // 2
    padded = np.pad(motion, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    kernel = np.ones(win) / win
    out = np.empty_like(motion)
    for j in range(33):
        for c in range(3):
            out[:, j, c] = np.convolve(padded[:, j, c], kernel, mode="valid")
    return out


# ---------------------------------------------------------------- 특징
FEATURE_SETS = ("raw", "norm", "motion", "dyn", "dynarm")


def feature_dim(feat: str) -> int:
    return {"raw": 99, "norm": 99, "motion": 99 + 12 + 1, "dyn": 33 + 12 + 1 + 2, "dynarm": 33 + 12 + 1 + 2 + 5}[feat]


def make_features(motion: np.ndarray, feat: str, fps: float = TARGET_FPS) -> np.ndarray:
    """(T,33,3) → (T,D).

    raw    : 베이스라인과 같음. 관절 좌표 99개 그대로.
    norm   : 골반 중심을 원점으로, 어깨 너비(영상별 중앙값)로 나눠 사람 크기·거리를 맞춤.
    motion : norm + 양 손목의 초당 속도(6)·가속도(6) + 상체 숙임 각도(1).
             해머질의 '급가속'과 삽질의 '허리 숙임'을 직접 넣어 준다.
    dyn    : 관절 좌표(자세 그 자체)는 빼고 '어떻게 움직이나'만 남김.
             관절 33개의 초당 속력(33) + 손목 속도·가속도(12) + 상체 숙임 각도(1)
             + 어깨 대비 손목 높이(2). 처음 보는 자세(앉기 등)에 덜 휘둘리게 하려는 것.
    dynarm : dyn + 팔 모양만 각도로 조금 되돌림 — 팔꿈치 굽힘 각(2), 위팔이 몸통에서
             들린 각(2), 두 손목 사이 거리(1). 해머질(팔을 머리 위로)과 삽질(팔을 아래로)을
             가르는 정보를, 몸 전체 좌표가 아닌 팔 각도로만 준다.
    """
    if feat == "raw":
        return motion.reshape(len(motion), -1)

    pelvis = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
    centered = motion - pelvis[:, None, :]
    sw = np.linalg.norm(motion[:, L_SHOULDER] - motion[:, R_SHOULDER], axis=1)
    scale = np.nanmedian(sw) if np.isfinite(sw).any() and np.nanmedian(sw) > 1e-3 else 1.0
    normed = centered / scale
    if feat == "norm":
        return normed.reshape(len(motion), -1)

    wrists = normed[:, [L_WRIST, R_WRIST]].reshape(len(motion), -1)   # (T,6)
    vel = np.gradient(wrists, axis=0) * fps
    acc = np.gradient(vel, axis=0) * fps
    shoulder_mid = (normed[:, L_SHOULDER] + normed[:, R_SHOULDER]) / 2
    torso = shoulder_mid  # 골반이 원점이므로 골반→어깨 벡터
    cosang = torso[:, 1] / (np.linalg.norm(torso, axis=1) + 1e-8)      # y가 위쪽
    bend = np.degrees(np.arccos(np.clip(cosang, -1, 1)))[:, None] / 90.0
    # 속도·가속도는 크기가 커서 대략 맞춰 줌
    if feat == "motion":
        return np.concatenate([normed.reshape(len(motion), -1), vel / 10.0, acc / 100.0, bend], axis=1)
    speed = np.linalg.norm(np.gradient(normed, axis=0) * fps, axis=2)            # (T,33)
    wrist_h = normed[:, [L_WRIST, R_WRIST], 1] - shoulder_mid[:, 1:2]              # (T,2)
    dyn = np.concatenate([speed / 10.0, vel / 10.0, acc / 100.0, bend, wrist_h], axis=1)
    if feat == "dyn":
        return dyn

    def angle(a, b, c):  # b에서 a와 c 사이 각도 (0~1로)
        v1, v2 = a - b, c - b
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8)
        return np.arccos(np.clip(cos, -1, 1)) / np.pi

    n = normed
    hip_mid = (n[:, L_HIP] + n[:, R_HIP]) / 2
    arm = np.stack([
        angle(n[:, L_SHOULDER], n[:, 13], n[:, L_WRIST]),      # 왼 팔꿈치
        angle(n[:, R_SHOULDER], n[:, 14], n[:, R_WRIST]),      # 오른 팔꿈치
        angle(hip_mid, n[:, L_SHOULDER], n[:, 13]),             # 왼 위팔 들림
        angle(hip_mid, n[:, R_SHOULDER], n[:, 14]),             # 오른 위팔 들림
        np.linalg.norm(n[:, L_WRIST] - n[:, R_WRIST], axis=1),  # 손 사이 거리 (어깨 너비 단위)
    ], axis=1)
    return np.concatenate([dyn, arm], axis=1)


def mirror(motion: np.ndarray) -> np.ndarray:
    """좌우 반전 (x 부호 뒤집고 왼쪽·오른쪽 관절 맞바꿈)."""
    m = motion.copy()
    m[..., 0] *= -1
    for a, b in MIRROR_PAIRS:
        m[:, [a, b]] = m[:, [b, a]]
    return m


# ---------------------------------------------------------------- 라벨 구간
def read_labels_csv(path: Path = LABELS_CSV):
    """labels.csv → {파일이름(확장자 제외): [(시작초, 끝초, 클래스), ...]}

    열: file, class, start_s, end_s, note
    한 파일에 여러 줄을 쓰면 섞인 영상의 구간 라벨이 된다.
    파일이 목록에 없으면 폴더 이름의 클래스로 영상 전체를 쓴다.
    class를 exclude로 쓰면 그 구간(시간을 비우면 영상 전체)을 학습·평가에서 뺀다.
    """
    segs: dict[str, list] = {}
    if not path.exists():
        return segs
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row.get("file") or "").strip()
            if not name or name.startswith("#"):
                continue
            name = Path(name).stem
            cls = row["class"].strip()
            if cls not in CLASSES and cls != "exclude":
                raise ValueError(f"labels.csv: 모르는 클래스 '{cls}' ({name})")
            s = float(row["start_s"]) if row.get("start_s", "").strip() else 0.0
            e = float(row["end_s"]) if row.get("end_s", "").strip() else float("inf")
            segs.setdefault(name, []).append((s, e, cls))
    return segs


def frame_labels(times: np.ndarray, segments, default_cls: str | None):
    """각 프레임의 클래스 번호. 라벨이 없는 프레임은 -1."""
    lab = np.full(len(times), -1, dtype=int)
    segments = segments or []
    cls_segs = [x for x in segments if x[2] != "exclude"]
    if cls_segs:
        for s, e, cls in cls_segs:
            lab[(times >= s) & (times <= e)] = CLASSES.index(cls)
    elif default_cls in CLASSES:
        lab[:] = CLASSES.index(default_cls)
    for s, e, cls in segments:
        if cls == "exclude":
            lab[(times >= s) & (times <= e)] = -1
    return lab


def windows(n: int, seq_len: int, stride: int):
    return [(s, s + seq_len) for s in range(0, n - seq_len + 1, stride)]


def window_label(lab: np.ndarray, valid: np.ndarray, s: int, e: int, min_frac=0.8):
    """창 안에서 한 클래스가 min_frac 이상이고 결측이 없을 때만 그 클래스, 아니면 -1."""
    if not valid[s:e].all():
        return -1
    seg = lab[s:e]
    if (seg < 0).mean() > 1 - min_frac:
        return -1
    vals, cnt = np.unique(seg[seg >= 0], return_counts=True)
    if len(vals) == 0 or cnt.max() < min_frac * (e - s):
        return -1
    return int(vals[cnt.argmax()])


# ---------------------------------------------------------------- 모델
class ActionMLP(nn.Module):
    """수업 제공 베이스라인과 같은 구조 (Flatten → 128 → 64 → 클래스)."""

    def __init__(self, seq_len=30, feat_dim=99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * feat_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionGRU(nn.Module):
    """시간 순서를 따라 읽는 순환 신경망. 마지막 은닉 상태로 분류."""

    def __init__(self, seq_len=30, feat_dim=99, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.head(h.mean(dim=1))


class ActionTCN(nn.Module):
    """1차원 합성곱으로 짧은 시간 패턴(내리침 순간 등)을 잡는 모델."""

    def __init__(self, seq_len=30, feat_dim=99, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feat_dim, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


MODELS = {"mlp": ActionMLP, "gru": ActionGRU, "tcn": ActionTCN}


def build_model(name, seq_len, feat_dim, num_classes=len(CLASSES)):
    return MODELS[name](seq_len=seq_len, feat_dim=feat_dim, num_classes=num_classes)


def setup_plot():
    """한글이 나오는 글꼴을 골라 matplotlib을 준비한다 (윈도우: 맑은 고딕)."""
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "AppleGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
