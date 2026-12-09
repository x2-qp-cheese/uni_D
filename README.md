# Uni-D

배터리 실험의 센서 로그와 이미지로 열폭주 단계(1~6)를 분류합니다. v21 학습 코드와 추론에 쓰는 모델을 올려뒀습니다. 대회 데이터는 별도로 필요합니다.

## 모델

같은 실험에서 나온 행을 무작위로 나누면 앞뒤 측정값이 학습과 검증에 각각 들어갈 수 있습니다. 그래서 실험 하나를 통째로 묶어 3-fold로 나눴습니다. 대회에서 따로 제공한 Validation은 최종 점수를 낼 때만 썼습니다. [데이터 분할](data.py#L245)

수치 모델은 전압·온도·압력 등의 현재값에 직전 변화율과 최근 15초·60초 통계를 붙였습니다. 예를 들어 온도는 지금 몇 도인지와 최근 얼마나 빠르게 올라갔는지를 같이 넣었습니다. 총 77개 특징으로 CatBoost를 학습했습니다. 먼저 `1 / (2,3) / (4,5,6)` 그룹으로 나눈 뒤 그룹 안의 단계를 구분합니다. [특징 코드](features.py#L185) · [CatBoost](numeric.py#L22)

이미지는 전체와 중앙 영역을 ResNet18에 넣어 특징을 뽑았습니다. 현재부터 120초 전까지 8개 시점을 잡고, 각 시점까지 같은 실험에서 찍은 가장 최근 프레임을 골라 TCN에 넣었습니다. 수치와 이미지 모델은 따로 학습했고, 마지막에 확률만 75:25로 섞었습니다. [이미지 특징](image_features.py#L91) · [시계열 모델](image_model.py#L37)

## 결과

이미지에 찍힌 내용이 실제로 도움이 되는지 보려고 같은 모델에 검정 이미지도 넣어봤습니다. 현재·과거 프레임의 픽셀만 검정으로 바꿨고, 촬영 시점과 `thermal_t` 같은 센서값은 그대로 뒀습니다. 네 조건 모두 같은 행에서 비교했습니다. [비교 코드](train.py#L78)

| 입력 | Train OOF | 별도 Validation |
| --- | ---: | ---: |
| 수치 | **0.898119** | **0.773851** |
| 이미지 | 0.730754 | 0.658387 |
| 수치 + 실제 이미지 | 0.894451 | 0.770463 |
| 수치 + 검정 이미지 | 0.897431 | 0.773815 |

6단계 Macro F1. Train OOF는 33,522행(78개 실험), 별도 Validation은 10,200행(19개 실험)입니다.

이 설정에선 실제 이미지를 섞었을 때 검정 이미지를 섞었을 때보다 점수가 낮았고, 수치만 썼을 때가 가장 높았습니다. v21 모델을 그대로 올린 건 이 비교를 다시 돌려볼 수 있게 하기 위해서입니다.

## 실행

의존성은 [requirements.txt](requirements.txt)에 있습니다. `D`에 대회 데이터 경로를 넣고 저장소 루트에서 실행합니다.

```text
battery_data_light/
  train/train.csv
  train/images/...
  validation/validation.csv
  validation/images/...
  test/test.csv
  test/images/...
  sample_submission.csv
```

### 추론

```bash
D=/path/to/battery_data_light
mkdir -p runs/v21_inference

python -u test.py \
  --data_dir "$D" \
  --model_dir models/v21 \
  --output runs/v21_inference/submission.csv \
  --sample_submission "$D/sample_submission.csv" \
  --image_device cuda:0 --encoder_batch_size 64 --jobs 4
```

CPU라면 `--image_device cpu`로 바꿉니다. `models/v21`에 ResNet18 가중치도 들어 있습니다. 읽을 수 있는 이미지만 써야 하는 경우 `--allow_partial_images`를 켜면 현재 이미지가 누락된 행은 수치 모델로 처리합니다. 손상된 이미지는 먼저 확인해야 합니다.

### 학습

```bash
D=/path/to/battery_data_light
mkdir -p runs/v21_main
set -o pipefail

python -u train.py \
  --data_dir "$D" \
  --output_dir runs/v21_main \
  --task_type GPU --devices 0 --gpu_ram_part 0.60 \
  --image_device cuda:0 --jobs 4 --folds 3 \
  --iterations 600 --image_epochs 12 \
  --encoder_batch_size 64 --image_batch_size 128 \
  --resume \
  2>&1 | tee runs/v21_main/train.log
```

- `--stage cv`는 교차검증, `--stage final`은 전체 Train 학습과 별도 Validation 평가만 실행합니다.
- 공개 코드에서는 실험 분할을 새로 생성합니다. 이전 실행의 분할이 있으면 `--split_manifest`로 지정할 수 있습니다. 같은 설정으로 이어서 실행할 때 `--resume`을 씁니다.
- 결과는 출력 폴더의 `cv/comparison.csv`와 `external_validation/report.json`에 저장됩니다.
