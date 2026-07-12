# Model Weights

This repository includes the pretrained checkpoints used for the PRCV 2026 Oral release. All files are stored directly in `weights/` for simple GitHub download.

## Main RSC-GestureNet Checkpoints

| File | Description |
| --- | --- |
| `weights/rsc_gesture_fusion.pt` | Main fusion checkpoint combining reliability-aware pose, static graph, raw temporal, and RGB descriptor branches. |
| `weights/rsc_gesture_plus.pt` | Reliability-enhanced RSC-GestureNet checkpoint. |
| `weights/rsc_gesture.pt` | Pose-focused RSC-GestureNet checkpoint. |
| `weights/pose_only_no_rgb.pt` | Ablation checkpoint without RGB descriptors. |

## Ablation Checkpoints

| File | Description |
| --- | --- |
| `weights/no_boundary.pt` | RSC-GestureNet ablation without the boundary term. |
| `weights/no_danger_loss.pt` | RSC-GestureNet ablation without the danger-aware loss. |
| `weights/no_dynamic_graph.pt` | RSC-GestureNet ablation without dynamic graph reasoning. |
| `weights/no_reliability.pt` | RSC-GestureNet ablation without reliability gating. |
| `weights/no_selective.pt` | RSC-GestureNet ablation without selective output. |
| `weights/no_stabilization.pt` | RSC-GestureNet ablation without output stabilization. |

## Generic Baselines

| File | Description |
| --- | --- |
| `weights/mlp_frame.pt` | Frame-level MLP baseline. |
| `weights/gru.pt` | GRU temporal baseline. |
| `weights/causal_tcn.pt` | Causal TCN baseline. |
| `weights/stgcn.pt` | ST-GCN baseline. |

## Traffic-Specific Reimplemented Baselines

| File | Description |
| --- | --- |
| `weights/task_specific_baselines/md_gcn_style_seed20260523.pt` | MD-GCN style reimplementation, seed 20260523. |
| `weights/task_specific_baselines/md_gcn_style_seed20260524.pt` | MD-GCN style reimplementation, seed 20260524. |
| `weights/task_specific_baselines/md_gcn_style_seed20260525.pt` | MD-GCN style reimplementation, seed 20260525. |
| `weights/task_specific_baselines/hpr_gcn_style_seed20260523.pt` | HLP/HPR-GCN style reimplementation, seed 20260523. |
| `weights/task_specific_baselines/hpr_gcn_style_seed20260524.pt` | HLP/HPR-GCN style reimplementation, seed 20260524. |
| `weights/task_specific_baselines/hpr_gcn_style_seed20260525.pt` | HLP/HPR-GCN style reimplementation, seed 20260525. |

## Notes

- Checkpoints are intended for the 17-joint, 5-channel pose representation described in the README.
- The training package writes new checkpoints to `outputs/<run_name>/best_model.pt`.
- Dataset redistribution is not included. Users should obtain CTPGesture from the official source and create compatible feature caches locally.
