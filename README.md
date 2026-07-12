# RSC-GestureNet

**Reliability-Aware Selective Causal Recognition of Chinese Traffic Police Gestures**  
**PRCV 2026 Oral**

This repository contains the official code release, pretrained model weights, and supplementary material for our PRCV 2026 Oral paper:

> **RSC-GestureNet: Reliability-Aware Selective Causal Recognition of Chinese Traffic Police Gestures**

RSC-GestureNet is a lightweight causal recognition framework for Chinese traffic police gesture understanding. It treats pose confidence as an explicit reliability signal, performs confidence-gated graph reasoning over body joints, aggregates temporal evidence causally, and emits calibrated commands selectively when the prediction is reliable.

![RSC-GestureNet framework](assets/framework.png)

## Authors and Affiliations

- Cheng Li<sup>1</sup>
- Renjun Gao<sup>2</sup>
- Boyi Fu<sup>2</sup>

<sup>1</sup> Academy of Interdisciplinary Studies, The Hong Kong University of Science and Technology, Hong Kong SAR, China  
<sup>2</sup> Faculty of Innovation Engineering, Macau University of Science and Technology, Macao SAR, China

## Highlights

- **Reliability-aware pose modeling:** low-confidence or unstable joints are down-weighted during graph reasoning.
- **Causal online recognition:** predictions use only past and current frames through 32-frame causal windows.
- **Selective command emission:** calibrated confidence and temporal consistency reduce unstable command flicker.
- **Unified traffic-gesture protocol:** RSC-GestureNet and traffic-specific MD-GCN/HLP-GCN reimplementations use the same CTPGesture v1 causal-window setting.
- **Released assets:** training code, pretrained weights, framework figure, and supplementary material are included directly in this repository.

## Abstract

Traffic police gestures are safety-critical perception cues for autonomous driving. A deployable recognizer must infer commands causally from continuous full-frame video, remain stable around transitional arm motion, and avoid over-trusting corrupted pose measurements. This study presents RSC-GestureNet, a reliability-aware selective causal recognizer, for Chinese traffic police gestures. The model treats pose confidence as a first-class signal: unreliable joints are down-weighted during graph reasoning, temporal evidence is aggregated causally, and calibrated predictions are selectively emitted through a reliability-aware inference rule. We further introduce CTPGesture-C, a reproducible feature-level corruption benchmark with seven pose/RGB degradation families, and an RGB-level diagnostic in which corrupted frames are reprocessed by MediaPipe before recognition. On the complete official CTPGesture v1 split, RSC-GestureNet achieves 93.33 +/- 0.24% accuracy, 91.71 +/- 0.27% macro-F1, 91.69 +/- 0.29% online macro-F1, 98.80 +/- 0.07% Early@10, 0.153 +/- 0.013 s TTC, and the best robust macro-F1 among evaluated methods. These results indicate that explicit pose-reliability modeling improves early, stable, and robust traffic-command recognition.

## Repository Layout

```text
.
+-- assets/
|   +-- framework.png
+-- configs/
|   +-- train.yaml
+-- docs/
|   +-- Supplementary_Materials.pdf
+-- src/
|   +-- rsc_gesturenet/
|       +-- baselines.py
|       +-- data.py
|       +-- model.py
|       +-- train.py
|       +-- train_baseline.py
+-- weights/
|   +-- rsc_gesture_fusion.pt
|   +-- rsc_gesture_plus.pt
|   +-- rsc_gesture.pt
|   +-- task_specific_baselines/
+-- train.py
+-- train_baseline.py
+-- requirements.txt
+-- WEIGHTS.md
```

## Environment

The code was prepared for Python 3.10+ and PyTorch. CPU execution is supported; CUDA is recommended for training.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Required packages:

```text
numpy
pandas
torch
pyyaml
```

For GPU training, install the PyTorch build that matches your local CUDA driver before or after installing the remaining requirements. See the official PyTorch installation selector for the correct command.

## Data Preparation

The training scripts expect pre-extracted CTPGesture pose/RGB training features at:

```text
data/processed/official_pose_rgb/train_pose_rgb.npz
```

The `.npz` file should contain:

- `video_ids`: video identifiers
- `poses`: object array of pose streams, each shaped `[frames, 17, 5]`
- `rgb`: object array of RGB descriptors, each shaped `[frames, 12]`
- `labels`: object array of frame labels

Each pose feature is `[u, v, confidence, delta_u, delta_v]` for one compact body joint. Coordinates are normalized and temporal deltas are causal. The official CTPGesture videos and labels are not redistributed in this repository; please obtain the dataset from the official source and build the feature cache according to your local data policy.

## Training RSC-GestureNet

Run from the repository root:

```bash
python train.py \
  --config configs/train.yaml \
  --data data/processed/official_pose_rgb/train_pose_rgb.npz \
  --out outputs/rsc_gesturenet \
  --device auto
```

On Windows PowerShell:

```powershell
python train.py --config configs/train.yaml --data data/processed/official_pose_rgb/train_pose_rgb.npz --out outputs/rsc_gesturenet --device auto
```

Outputs are written to:

```text
outputs/rsc_gesturenet/
+-- best_model.pt
+-- training_history.csv
+-- internal_validation_split.json
```

The official test split is not used by these training scripts. Checkpoint selection is performed using an internal validation split sampled from training videos only.

## Training Reimplemented Baselines

This repository also includes controlled protocol-level reimplementations of MD-GCN and HLP-GCN style traffic-police gesture baselines. These are not author-released official implementations; they follow the architectural descriptions used for the supplementary analysis.

```bash
python train_baseline.py --model md_gcn --config configs/train.yaml --data data/processed/official_pose_rgb/train_pose_rgb.npz --out outputs/md_gcn --device auto
python train_baseline.py --model hlp_gcn --config configs/train.yaml --data data/processed/official_pose_rgb/train_pose_rgb.npz --out outputs/hlp_gcn --device auto
```

## Pretrained Weights

All released checkpoints are available under [`weights/`](weights/). The main checkpoints are:

- `weights/rsc_gesture_fusion.pt`: full fusion model checkpoint
- `weights/rsc_gesture_plus.pt`: calibrated/reliability-enhanced checkpoint
- `weights/rsc_gesture.pt`: pose-focused RSC-GestureNet checkpoint

A detailed checkpoint index is provided in [`WEIGHTS.md`](WEIGHTS.md). Because the files are small, they are stored directly in the repository for convenient GitHub download.

## Supplementary Material

The supplementary PDF can be downloaded directly from:

- [`docs/Supplementary_Materials.pdf`](docs/Supplementary_Materials.pdf)

It includes protocol safeguards, statistical checks, deployment cost, residual-error analysis, robustness details, and baseline-reimplementation notes.

## Citation

If this repository is useful for your research, please cite:

```bibtex
@inproceedings{li2026rscgesturenet,
  title     = {RSC-GestureNet: Reliability-Aware Selective Causal Recognition of Chinese Traffic Police Gestures},
  author    = {Li, Cheng and Gao, Renjun and Fu, Boyi},
  booktitle = {Proceedings of the Pattern Recognition and Computer Vision Conference},
  year      = {2026},
  note      = {PRCV 2026 Oral}
}
```

## License

This project is released under the MIT License. Dataset access and third-party data usage must follow the licenses and terms of the original data providers.
