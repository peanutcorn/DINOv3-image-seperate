# 실제 검증 기록

## 2026-12-09 리팩토링 검증

- `scripts/run_experiment.py`의 단일 `run()` 함수를 설정 검증, 분할, 특징 추출,
  분류기 생성, 체크포인트 저장 함수로 분리했습니다. 주석과 docstring을 한글로
  정리했습니다. 실행 메시지와 결과 파일 형식은 바꾸지 않았습니다.
- 단위 테스트 **14 passed**, Ruff check/format 통과.
- 리팩토링 후 GPU Smoke(세 모델)와 CPU Smoke(ResNet18 두 모델)를 다시 실행해
  각각 `results/20261018_132701_947101_smoke/`, `results/20261018_132715_155329_smoke/`와
  비교했습니다. `best_model.pt` 가중치, `history.json`, Accuracy/Macro F1,
  split ID가 **모두 동일**했습니다. 기존 특징 캐시도 그대로 재사용됐습니다
  (`cache_hit=True`).
- `results/`를 Git에 포함하도록 변경했습니다. smoke 체크포인트만 제외합니다.

## 2026-10-18 추가 검증: CPU / NVIDIA GPU 선택

- 하드웨어: **NVIDIA GeForce RTX 4080 SUPER**, VRAM 16GB, NVIDIA 드라이버 610.88.
- 프로젝트 `.venv`에 공식 CUDA 12.8 빌드 `torch 2.9.1+cu128`,
  `torchvision 0.24.1+cu128`을 설치했습니다. 전역 Python 패키지는 변경하지 않았습니다.
- `torch.cuda.is_available() == True`와 실제 CUDA 텐서 연산을 확인했습니다.
- 기본 YAML의 `device: prompt`에 따라 실행 시 `1: CPU`, `2: NVIDIA GPU`를
  입력받습니다. `--device cpu/cuda/auto`로 메뉴를 생략할 수도 있습니다.
- Smoke Test의 CPU 강제 설정을 제거해 선택한 장치에서 최소 실험을 실행합니다.
- GPU 미지원·잘못된 입력·입력 없음·자동 선택에 대한 테스트 6개를 추가했습니다.
- 전체 단위 테스트: **14 passed**. Ruff: **All checks passed**.
- 실제 메뉴에 `2`를 입력한 GPU Smoke Test에서 **세 모델 모두 정상 종료**:
  `results/20261018_132701_947101_smoke/`.
  `environment.json`에 `cuda`, RTX 4080 SUPER, CUDA 빌드 버전이 기록됐습니다.
- 실제 메뉴에 `1`을 입력한 CPU Smoke Test에서 **ResNet18 Frozen과 Fine-tuning 정상 종료**:
  `results/20261018_132715_155329_smoke/`.
- 최초 GPU 검증은 sandbox 네트워크 제한으로 HF HEAD 재시도가 발생해 중단하고,
  재실행 시 `HF_HUB_OFFLINE=1`로 앞서 받은 공식 모델 캐시를 사용했습니다.
  이 환경 변수는 검증 명령에만 설정했으며 프로그램 기본 동작을 변경하지 않았습니다.
- 전체 데이터·다중 Seed 본 실험은 실행하지 않았습니다. 아래의 과거 CPU 전용
  환경 기록은 변경 전 상태이며, 현재 프로젝트 venv에서는 CPU/GPU 모두 지원합니다.

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py
# 1 또는 2 입력
```

## 2026-10-18 추가 검증: 로그인 경로 수정 및 DINOv3 성공

이전 실행기가 `HF_HOME`을 프로젝트 캐시로 변경하면서 `hf auth login`의 기본
토큰 저장 위치와 달라지는 문제가 있었습니다. 기본 토큰 파일은 있었지만
실행기가 찾던 프로젝트 토큰 파일은 없었습니다. 실행기가 `HF_HOME`을 변경하지
않고 `HF_HUB_CACHE`만 지정하도록 수정했습니다. 토큰 값은 출력하지 않았습니다.

- 수정 후 저장된 로그인 감지 및 공식 `preprocessor_config.json` 인증 접근 성공.
- 단위 테스트: **8 passed**.
- 실제 공식 사전학습 DINOv3-S + CIFAR-10 CPU Smoke Test **정상 종료**.
  학습 10장, 검증 20장, 테스트 20장, Seed 42, 1 epoch입니다.
- 실행: `.\\.venv\\Scripts\\python.exe scripts/run_experiment.py --smoke --models dinov3_frozen`
- 결과: `results/20261018_132058_529625_smoke/`.
- 따라서 아래 2026-10-08 기록의 DINOv3 인증 차단 및 공식 가중치 미검증 상태는
  이번 검증으로 해소됐습니다. 전체 데이터·다중 Seed·GPU 본 실험은 여전히
  미실행이며, Smoke 결과를 연구 성능으로 해석하면 안 됩니다.

## 2026-10-08 최초 검증

검증일: 2026-10-08 (Asia/Seoul). 본 문서는 실제 실행한 내용만 기록합니다.

## 생성 파일

- `requirements.txt`, `.gitignore`, `configs/default.yaml`
- `src/__init__.py`, `dataset.py`, `models.py`, `features.py`, `train.py`, `evaluate.py`, `utils.py`
- `scripts/__init__.py`, `run_experiment.py`, `compare_results.py`
- `tests/test_dataset.py`, `test_models.py`, `test_training.py`, `test_comparison.py`, `test_dino.py`
- `README.md`, `VALIDATION.md`

`data/`, `cache/`, `results/`, `.venv/`는 실행 생성물이며 Git에서 제외합니다.
(2026-12-09부터 `results/`는 커밋합니다. 위 리팩토링 검증 항목 참고.)
`cache/download_cifar_verified.py`는 이번 다운로드 검증용 임시 도구이며 프로젝트
실행에 필요하지 않습니다. 공식 서버의 byte range로 받은 파일을 torchvision의
공식 CIFAR-10 MD5 `c58f30108f718f92721af3b95e74349a`와 대조했습니다.

## 환경

- 호스트에 Python 3.10.11만 설치되어 있어 이번 실행은 해당 버전을 사용했습니다.
  권장 Python 3.11에서의 실행은 미검증입니다.
- PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu; CUDA 없음.
- 전역 Transformers 4.44.2는 변경하지 않았습니다. 프로젝트 `.venv`를
  `--system-site-packages`로 만들고 Transformers 4.56.2, huggingface-hub 0.36.2,
  tokenizers 0.22.2를 그 환경에만 설치했습니다.
- 기존 환경 패키지 중 sam3/open-clip-torch의 의존성 충돌 경고가 있었습니다.
  이 프로젝트는 해당 패키지를 사용하지 않습니다. 팀원은 README처럼 새
  Python 3.11 venv에 전체 requirements를 설치하는 방식이 권장됩니다.

## 테스트 및 확인한 기능

```powershell
.\.venv\Scripts\python.exe -m pytest -q
python -m ruff check src scripts tests
```

최종 전체 단위 테스트: **8 passed**. Ruff 검사: **All checks passed**.

1. 클래스 균형, 분할 비중, train/validation 분리, 고정 Seed, Nested Sampling.
2. ResNet18 Frozen 특징 차원, 파라미터 동결.
3. 부분 fine-tuning의 trainable 계층과 frozen BatchNorm 통계 유지.
4. validation 최저 loss 상태 복원과 동일 Seed 학습 재현.
5. 특징 캐시의 값/라벨 일치, 재사용, 변경된 메타데이터로 무효화.
6. 단일 Seed에서 SD를 만들어내지 않고 비교 그래프 생성.
7. 중복 실험 행을 반복 Seed 결과로 집계하지 않도록 거부.
8. 작은 **임의 초기화** DINOv3 테스트 모델을 로컬로 저장/로딩하여
   AutoModel, 공식 processor API, pooled CLS shape, 동결을 오프라인 검증.
   임의 초기화 모델은 tests의 임시 디렉터리에서만 사용하며 실험 실행기에
   대체 모델로 사용하지 않습니다.

## 실제 CIFAR-10 + 사전학습 ResNet18 Smoke Test

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --smoke --models resnet18_frozen resnet18_finetune
```

정상 종료 (exit code 0). 결과:
`results/20261008_134448_395384_smoke/`.

학습 10장, 검증 20장, 테스트 20장, Seed 42, 1 epoch, CPU.
Frozen 특징은 train pool 100장 + validation 20장 + test 20장에서 추출하고,
그중 클래스별 1장씩의 학습 10장을 선택했습니다.

| 모델 | Accuracy | Macro F1 | 학습 가능 파라미터 |
| --- | ---: | ---: | ---: |
| ResNet18 Frozen + Linear | 0.20 | 0.080672 | 5,130 |
| ResNet18 Fine-tuning (layer4 + fc) | 0.05 | 0.015385 | 8,398,858 |

**이 결과는 파이프라인 검증용이며 연구 성능 비교에 사용할 수 없습니다.**
CSV, 최적 체크포인트, 손실 이력, 클래스별 지표, confusion matrix PNG/JSON,
평균/SD 표, Accuracy/Macro F1/학습 시간/추출 포함 시간 그래프가 생성됐습니다.
비교 그래프를 직접 열어 smoke 표시, 축, 범례를 확인했습니다.

추가 통합 실행:

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --smoke --models dinov3_frozen resnet18_frozen resnet18_finetune
```

결과: `results/20261008_134510_817086_smoke/`, 정상 종료 (exit code 0).

- DINOv3 processor 접근은 **HTTP 401**로 실패했습니다. 실패 기록은 해당
  폴더의 `failures.json`에 있습니다.
- DINOv3를 건너뛴 뒤 두 ResNet18 실험이 완료되는 것을 확인했습니다.
- Frozen 결과의 `cache_hit=True`, 원래 추출 시간 유지가 확인됐습니다.
- 두 실행에서 동일 test Accuracy/Macro F1과 동일 split hash가 확인됐습니다.
- `best_model.pt`를 `weights_only=True`로 다시 읽는 데 성공했습니다.

## 외부 접근 실패와 미검증 항목

- 별도 공식 DINOv3 `config.json` 요청은 **HTTP 403**으로 거부됐습니다.
  실행기에서 processor 요청은 HTTP 401이었습니다. 접근 승인/인증이 필요합니다.
  [공식 모델 페이지](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)에서
  조건을 확인하고 접근 승인된 계정으로 `hf auth login` 또는 `HF_TOKEN`을
  설정한 뒤 다시 실행하세요. **공식 DINOv3 사전학습 가중치의 실제 특징 추출 및
  분류 성능은 미검증**입니다.
- 최초 sandbox 실행의 CIFAR 다운로드는 Windows socket access 오류
  (WinError 10013)로 실패했습니다. 허용된 네트워크 실행으로 공식 파일을
  다운로드한 뒤 로컬 smoke test는 정상 완료했습니다.
- 전체 데이터 4개 비율 × 3개 Seed 본 실험, Python 3.11, GPU 실행은 수행하지
  않았습니다. 해당 성능 수치나 표준편차를 생성하지 않았습니다.
- EfficientNet-B0 및 Streamlit 데모는 선택 확장으로 남겨두었습니다.
  핵심 실험과 단순한 코드 구조를 우선했습니다.

## 다음 실행

1. 팀 공통 Python 3.11 venv를 README대로 설치합니다.
2. DINOv3 접근 승인/인증 후 `--smoke --models dinov3_frozen`을 실행합니다.
3. 우선 단일 Seed의 전체 비율을 실행합니다.
4. GPU에서 `--seeds 42 43 44`로 세 모델 본 실험을 실행합니다.
5. `summary.csv`의 실제 Seed 수와 결과의 smoke 여부를 확인하고 보고서에
   CIFAR 확대 한계, 사전학습 조건 차이, 캐시 공유 시간의 의미를 명시합니다.

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --models resnet18_frozen
.\.venv\Scripts\python.exe scripts/run_experiment.py
.\.venv\Scripts\python.exe scripts/run_experiment.py --seeds 42 43 44
```
