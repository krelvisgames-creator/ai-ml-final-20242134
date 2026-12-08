"""지금 켜져 있는 환경에서 이 레포가 쓰는 라이브러리 버전을 읽어 requirements.txt를 다시 쓴다.

실행 (수업용 환경을 켠 상태에서):  python scripts/write_requirements.py
"""
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["mediapipe", "opencv-python", "protobuf", "numpy", "pandas",
            "torch", "scikit-learn", "matplotlib", "pillow"]

lines = [f"# Python {platform.python_version()} 에서 확인한 버전 (scripts/write_requirements.py 로 생성)"]
missing = []
for name in PACKAGES:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        missing.append(name)

if missing:
    print("이 환경에 없는 라이브러리:", ", ".join(missing))
    print("수업용 환경(ai_ml_final)이 켜져 있는지 확인하세요. requirements.txt는 바꾸지 않았습니다.")
else:
    (ROOT / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n저장: requirements.txt")
