# Paper Information

**Title:** RSC-GestureNet: Reliability-Aware Selective Causal Recognition of Chinese Traffic Police Gestures

**Venue:** PRCV 2026 Oral

**Authors:** Cheng Li, Renjun Gao, Boyi Fu

## Affiliations

- Cheng Li: Academy of Interdisciplinary Studies, The Hong Kong University of Science and Technology, Hong Kong SAR, China
- Renjun Gao: Faculty of Innovation Engineering, Macau University of Science and Technology, Macao SAR, China
- Boyi Fu: Faculty of Innovation Engineering, Macau University of Science and Technology, Macao SAR, China

## Abstract

Traffic police gestures are safety-critical perception cues for autonomous driving. A deployable recognizer must infer commands causally from continuous full-frame video, remain stable around transitional arm motion, and avoid over-trusting corrupted pose measurements. This study presents RSC-GestureNet, a reliability-aware selective causal recognizer, for Chinese traffic police gestures. The model treats pose confidence as a first-class signal: unreliable joints are down-weighted during graph reasoning, temporal evidence is aggregated causally, and calibrated predictions are selectively emitted through a reliability-aware inference rule. We further introduce CTPGesture-C, a reproducible feature-level corruption benchmark with seven pose/RGB degradation families, and an RGB-level diagnostic in which corrupted frames are reprocessed by MediaPipe before recognition. On the complete official CTPGesture v1 split, RSC-GestureNet achieves 93.33 +/- 0.24% accuracy, 91.71 +/- 0.27% macro-F1, 91.69 +/- 0.29% online macro-F1, 98.80 +/- 0.07% Early@10, 0.153 +/- 0.013 s TTC, and the best robust macro-F1 among evaluated methods. These results, together with calibration, selective-risk, statistical, adaptive-branching, and image-level re-extraction analyses, indicate that explicit pose-reliability modeling improves early, stable, and robust traffic-command recognition.
