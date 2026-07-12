from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


LABEL_NAMES = [
    "No gesture",
    "Stop",
    "Forward",
    "Left Turn",
    "Left Turn Waiting",
    "Right Turn",
    "Lane Changing",
    "Slow Down",
    "Pull Over",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_pose_rgb_train(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {
        "ids": [str(v) for v in z["video_ids"].tolist()],
        "videos": [np.asarray(v, dtype=np.float32) for v in z["poses"].tolist()],
        "rgb": [np.asarray(v, dtype=np.float32) for v in z["rgb"].tolist()],
        "labels": [np.asarray(v, dtype=np.int64) for v in z["labels"].tolist()],
    }


def boundary_targets(y: np.ndarray, radius: int = 2) -> np.ndarray:
    b = np.zeros_like(y, dtype=np.float32)
    changes = np.where(y[1:] != y[:-1])[0] + 1
    for c in changes:
        lo, hi = max(0, c - radius), min(len(y), c + radius + 1)
        b[lo:hi] = 1.0
    return b


def make_windows(split: dict, window: int, stride: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[str, int]], np.ndarray]:
    xs, ys, bs, meta, rs = [], [], [], [], []
    for vid, pose, labels, rgb in zip(split["ids"], split["videos"], split["labels"], split["rgb"]):
        b = boundary_targets(labels)
        for end in range(window, len(labels) + 1, stride):
            start = end - window
            xs.append(pose[start:end])
            ys.append(labels[end - 1])
            bs.append(b[end - 1])
            meta.append((vid, end - 1))
            rs.append(rgb[start:end])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(bs, dtype=np.float32),
        meta,
        np.asarray(rs, dtype=np.float32),
    )


def train_validation_indices(meta: List[Tuple[str, int]], val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    videos = np.asarray([m[0] for m in meta])
    unique = np.asarray(sorted(set(videos.tolist())))
    rng = np.random.default_rng(seed)
    if len(unique) >= 2:
        shuffled = unique.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        n_val = min(n_val, len(shuffled) - 1)
        val_videos = set(shuffled[:n_val].tolist())
        val_idx = np.asarray([i for i, vid in enumerate(videos) if vid in val_videos], dtype=np.int64)
        train_idx = np.asarray([i for i, vid in enumerate(videos) if vid not in val_videos], dtype=np.int64)
        return train_idx, val_idx, sorted(val_videos)

    perm = rng.permutation(len(meta))
    n_val = max(1, int(round(len(perm) * val_ratio)))
    n_val = min(n_val, max(1, len(perm) - 1))
    val_idx = np.asarray(sorted(perm[:n_val].tolist()), dtype=np.int64)
    train_idx = np.asarray(sorted(perm[n_val:].tolist()), dtype=np.int64)
    return train_idx, val_idx, unique.tolist()


class PoseWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, boundary: np.ndarray, rgb: np.ndarray):
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.boundary = torch.from_numpy(boundary.astype(np.float32))
        self.rgb = torch.from_numpy(rgb.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.rgb[idx], self.y[idx], self.boundary[idx]


def class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def augment_pose_batch(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    jitter = torch.randn_like(x[..., :2]) * (0.018 * strength)
    drop = (torch.rand_like(x[..., 2:3]) < (0.045 * strength)).float()
    return torch.cat(
        [
            x[..., :2] + jitter + drop * torch.randn_like(x[..., :2]) * (0.11 * strength),
            x[..., 2:3] * (1.0 - 0.82 * drop),
            x[..., 3:5] + torch.randn_like(x[..., 3:5]) * (0.010 * strength),
        ],
        dim=-1,
    )


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(f1s))

