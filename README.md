# 공사 작업자 작업 상태 분류 (해머질 · 삽질 · 대기)

인공지능과 머신러닝 기말 프로젝트 · 유준하 (20242134)

작업 구역 옆 눈높이 카메라 영상에서 MediaPipe 3D 키포인트를 뽑아, 작업자가 **해머질 / 삽질 / 대기** 중 무엇을 하는지 1초 단위로 판정하고 **작업률**(작업한 시간 ÷ 전체 시간)을 계산합니다.

## 1. 환경과 설치

- Python 3.10

```bash
pip install -r requirements.txt
```

## 2. 폴더 구성

```
scripts/
  p1_create_raw_keypoints.py   영상 → 키포인트 (.npz, fps 포함)  ※ 원본 영상이 있을 때만
  p1_2_post_processing.py      결측 프레임 보간, 30fps로 맞춤
  p2_create_dataset.py         1초 창 자르기, 영상 단위 분할, 입력 특징 선택
  p3_train.py                  학습 + 검증·시험 평가 (혼동 행렬 저장)
  p4_predict.py                시험 영상 프레임별 예측, 작업률
  p5_demo_video.py             데모 영상 (예측 라벨 · 확신도 · 오답 표시)  ※ 원본 영상이 있을 때만
  run_cv.py                    영상 단위 5분할 교차 검증 (실험 비교용)
utils/common.py                공통 전처리 · 특징 · 모델 정의
data/
  raw_keypoints/<클래스>/      학습·검증용 키포인트
  test_keypoints/<클래스>/     시험용 키포인트 (학습에 쓰지 않음)
  labels.csv                   구간 라벨 (영상 안에서 실제 동작 구간, 제외할 영상)
  sources.csv                  영상별 출처
checkpoints/                   학습된 모델
results/                       실험 결과 (cv_experiments.csv, 혼동 행렬, 타임라인)
```

원본 영상은 개인정보와 용량 때문에 올리지 않았습니다. 키포인트만으로 아래 순서를 다시 실행할 수 있습니다.

## 3. 다시 실행하는 순서 (p1_2 → p2 → p3 → p4)

```bash
# 1) 키포인트 후처리
python scripts/p1_2_post_processing.py

# 2) 데이터셋 (최종 모델 설정: 움직임 특징 + 팔 각도, 53차원)
python scripts/p2_create_dataset.py --feat dynarm --smooth 5 --tag final

# 3) 학습 (최종 모델: TCN)
python scripts/p3_train.py --data final --model tcn --standardize --exp final

# 4) 시험 영상 예측 → results/final/predict/ (2초 상태 유지 규칙 기본 적용, --hold 0 이면 끔)
python scripts/p4_predict.py --exp final
```

보고서의 시험 결과는 저장된 최종 모델 `checkpoints/final_E8.pth`로 냈습니다: `python scripts/p4_predict.py --exp final_E8`

베이스라인(수업 제공 MLP)과 비교하려면:

```bash
python scripts/p2_create_dataset.py --feat raw --tag baseline
python scripts/p3_train.py --data baseline --model mlp --exp baseline
```

보고서의 실험 표를 다시 만들려면 (영상 단위 5분할 교차 검증, 결과는 `results/cv_experiments.csv`):

```bash
python scripts/run_cv.py --exp E1_baseline --feat raw --model mlp
python scripts/run_cv.py --exp E8 --feat dynarm --smooth 5 --model tcn --standardize
```

## 4. 데모 실행

원본 영상이 있을 때만 가능합니다.

```bash
# (선택) 얼굴 모자이크 → data/raw_videos/blurred/<같은 이름>.mp4
python scripts/p6_blur_face.py data/raw_videos/test/hammer/<영상>.mp4

# 데모 영상 (여러 영상을 이어 붙일 수 있음, --name 으로 화면에 띄울 이름 지정)
python scripts/p5_demo_video.py --exp final_E8 --video <영상1>.mp4 --name 시험1 --video <영상2>.mp4 --name 시험2 --out 데모.mp4
```

결과: `results/<exp>/demo/`

## 5. 결과 요약

영상 단위 5분할 교차 검증 (macro F1, 시드 3개 평균은 표시)

| 실험 | 입력 | 모델 | F1 |
|---|---|---|---|
| E1 베이스라인 | 관절 좌표 99 | 제공 MLP | 0.766 |
| E3 | 좌표 + 손목 속도·가속도 + 숙임 각도 | MLP | 0.823 |
| E4b | 같음 | TCN | 0.866 (시드 3개) |
| E6 | 좌표 빼고 움직임만 48 | TCN | 0.903 (시드 3개) |
| E7 | E6 + 팔 각도 5 = 53 | TCN | 0.910 (시드 3개) |
| **E8 최종** | **E7과 같음, 튜토리얼 라벨 수정** | **TCN** | **0.929 (시드 3개), 정확도 93.3%** |

### 처음 보는 시험 영상 (4개, 151초, 프레임 단위, 2초 규칙 적용)

| 시험 영상 | 정확도 | 작업률 예측 / 정답 |
|---|---|---|
| 여성 해머질 (분홍 막대) | **99.9%** | 81% / 82% |
| 실제 삽질 (유튜브) | 65.9% | 66% / 100% |
| 남성 삽질 흉내 + 해머질 (막대) | 44.5% | 88% / 88% |
| 여성 삽질 흉내 (맨손) | 35.0% | 12% / 58% |
| **전체** | **57.9%** (규칙 전 51.8%) | 작업/대기 구분 70.1% |

클래스별: 해머질 96.5% · 대기 78% · 실제 삽질 66% · 흉내 삽질 0%.
흉내 삽질은 학습 삽질(모두 실제 삽 작업)과 몸 쓰임이 달라 막대 흉내는 해머질로, 맨손 흉내는 대기로 판정했습니다.
라벨 기준: 작업이 아닌 모든 상태(서기·앉기·담배·도구 고쳐 잡기·손짓)는 대기, 작업 중 2초 미만 멈춤은 작업 (`data/labels.csv` 주석 참고).

## 6. 데이터 출처

| 클래스 | 학습 영상 | 출처 |
|---|---|---|
| 해머질 | 7 | 유튜브 영상 3 + 쇼츠 3 (주소는 `data/sources.csv`, 기준 미달 1개는 labels.csv에서 제외) |
| 삽질 | 6 | 유튜브 영상 3 + 쇼츠 3 (주소는 `data/sources.csv`) |
| 대기 | 8 | 직접 촬영 (12/6, 12/8 · 4명 · 촬영 동의) |
| 시험 | 4 | 직접 촬영 3 (12/8 저녁 실내 복도, 2명, 동의) + 실제 삽질 유튜브 1 (`data/sources.csv`) |
