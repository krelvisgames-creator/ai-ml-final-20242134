# 공사 작업자 작업 상태 분류 (해머질 · 삽질 · 대기)

인공지능과 머신러닝 기말 프로젝트 · 유준하 (20242134)

작업 구역 옆 눈높이 카메라 영상에서 MediaPipe 3D 키포인트를 뽑아, 작업자가 **해머질 / 삽질 / 대기** 중 무엇을 하는지 1초 단위로 판정하고 **작업률**(작업한 시간 ÷ 전체 시간)을 계산합니다.

## 1. 환경과 설치

- Python 3.10 (버전은 `requirements.txt`에 고정, 다른 노트북에서 재실행해 시험 결과가 같게 나오는 것을 확인함)

```bash
git clone https://github.com/krelvisgames-creator/ai-ml-final-20242134.git
cd ai-ml-final-20242134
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
  p6_blur_face.py              데모용 얼굴 모자이크  ※ 원본 영상이 있을 때만
  p7_viser_view.py             viser로 3D 뼈대 + 프레임별 예측을 브라우저에서 돌려 보기 (영상 없이 키포인트만으로 실행)
  write_requirements.py        지금 환경의 라이브러리 버전으로 requirements.txt 생성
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
python scripts/run_cv.py --exp E8 --feat dynarm --smooth 5 --model tcn --standardize --seed 42   # 시드 1, 2도 같은 방식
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

데모 영상 오른쪽 패널에는 모델이 실제로 보는 입력(MediaPipe 3D 관절 33개 뼈대)과 최근 1초(모델 입력 창)의 손목 궤적을 그립니다. 뼈대 색은 지금 예측 클래스입니다.

### 3D 뼈대 보기 (viser, 선택)

```bash
pip install viser
python scripts/p7_viser_view.py --exp final_E8 --name 여자_해머   # 브라우저로 http://localhost:8080
```

원본 영상이 없어도 레포의 키포인트만으로 돌아갑니다. 재생·속도·프레임 슬라이더와 지금 예측·정답이 표시됩니다.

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

분할 단위 주의: E1~E8은 잘라 낸 파일 단위로 나눠서, 한 원본 영상에서 사람별로 자른 두 조각이 학습·검증에 갈라진 경우가 2쌍 있었습니다(`Hammer01_mid/right`, `KakaoTalk_..._164601402_black/grey`). 지금 `p2_create_dataset.py`는 원본 영상 단위로 묶어 나눕니다. 이 방식으로 최종 설정을 다시 돌린 결과는 **F1 0.922 (시드 3개: 0.921 · 0.916 · 0.928), 정확도 93.3%**로 차이가 시드 간 차이 수준입니다(`results/G8_s*`). 위 명령으로 E8을 다시 돌리면 이 값이 나옵니다.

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
