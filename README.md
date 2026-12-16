# Computer Vision Project 2 — Aquarium 해양 생물 검출 및 다중 CNN 비교

## 1. 프로젝트 구조
- `Project2_training.ipynb`: Stage 1 객체 검출기(`YOLOv8n`) 파인튜닝 + Stage 2 다중 CNN 4종 비교 학습 + Hyperparameter 변화 실험 + 최종 `.pth` 저장 + OpenCV 직접 시각화 검증
- `Project2_inference.ipynb`: 저장된 `.pth` 및 `yolo_detector.pt`를 불러와 `inference(model, image_path)` 규격으로 추론 및 OpenCV 직접 시각화를 수행하는 테스트용 노트북
- `weights/` *(학습 실행 시 자동 생성)*:
  - `yolo_detector.pt`: Stage 1 Bounding Box 추출용 YOLO 가중치
  - `best_cnn_model.pth`: 최종 선택된 CNN 분류기 파라미터 (`.pth`)
- `results/` *(학습 실행 시 자동 생성)*:
  - `eda_class_counts.csv`, `eda_class_distribution.png`
  - `model_comparison.csv`, `model_comparison_curves.png`, `model_comparison_bar.png`, `confusion_matrices.png`
  - `hyperparameter_experiments.csv`, `hyperparameter_comparison.png`
  - `sample_detections.png`

---

## 2. 비교 CNN 아키텍처 4종
1. **`CustomCNN` (직접 설계)**: Stem + Residual-SE Block × 4 + Global Average Pooling + FC 분류 헤드
2. **`ModifiedResNet18` (전이학습 + 레이어 추가/변경)**: 사전학습 ResNet18 백본 + **CBAM(Channel & Spatial Attention)** 모듈 추가 + 2-Layer FC 분류 헤드
3. **`ModifiedMobileNetV3` (전이학습 + 레이어 추가/변경)**: 사전학습 MobileNetV3-Large 백본 + **Depthwise-Separable Conv 정제 블록** 추가 + 커스텀 분류 헤드
4. **`ModifiedEfficientNetB0` (전이학습 + 레이어 추가/변경)**: 사전학습 EfficientNet-B0 백본 + **Conv-BN-SiLU-SE 정제 블록** 추가 + 커스텀 분류 헤드

---

## 3. 실행 환경별 가이드 (Intel Arc A770 Linux / Google Colab)

### A. Intel Arc A770 Linux Jupyter 환경
1. PyTorch XPU(`torch.xpu`)가 활성화된 가상환경에서 Jupyter 커널을 선택합니다.
2. 필요 시 미설치 패키지(`ultralytics`, `kagglehub`, `opencv-python`, `scikit-learn`, `seaborn`, `pyyaml`, `pandas`, `tqdm`)는 노트북 첫 번째 셀이 자동으로 설치합니다(`torch`는 기존 XPU 환경을 유지하기 위해 건드리지 않습니다).
3. `Project2_training.ipynb`를 위에서부터 순서대로 실행합니다.
   - `get_device()`가 자동으로 `torch.device("xpu")`를 감지하여 CNN 학습 및 추론에 사용합니다.
   - Stage 1 YOLO 학습 시 Ultralytics 버전에 따라 XPU 백엔드 호환 이슈가 발생하면 자동으로 CPU로 폴백하도록 안전 처리되어 있습니다.

### B. Google Colab 환경
1. 런타임 유형을 **GPU (T4 등)** 로 변경합니다.
2. `Project2_training.ipynb`를 업로드하고 순서대로 실행하면 Google Drive 마운트 및 `cuda` 디바이스가 자동 설정됩니다.

---

## 4. 최종 제출 체크리스트 (12월 17일 목요일 23:59까지)
제출 시 아래 파일들을 하나의 `.zip` 파일로 압축하여 제출해야 합니다.

1. **소스코드 2개 (`.ipynb`)** — 파일명 규칙 확인:
   - 학습용: `Project2_{팀번호}_{이름}_{학번}_training.ipynb` (또는 강의 공지에 맞춘 파일명)
   - 테스트용: `Project2_{팀번호}_{이름}_{학번}_inference.ipynb`
2. **학습 파라미터 파일 (`.pth`)**: `weights/best_cnn_model.pth` *(함께 사용하는 `weights/yolo_detector.pt` 포함 여부 확인)*
3. **Solution PDF (보고서)**: 파일명은 이름, 학번 혹은 팀번호로 지정
4. **PPT 슬라이드 (`.pptx`)**
5. **발표 동영상**: 10~12분, 최대 200MB 이하로 압축, 팀원 전원 참여 및 발표자 모습 화면 노출

> **다음 단계**: 서버에서 `Project2_training.ipynb` 실행이 끝나면 `results/` 폴더의 `.csv` 및 `.png` 결과물을 공유해 주세요. 실제 실험 수치를 바탕으로 **보고서(Solution PDF용)** 와 **발표용 PPT / 대본**까지 바로 정리해 드릴 수 있습니다.
