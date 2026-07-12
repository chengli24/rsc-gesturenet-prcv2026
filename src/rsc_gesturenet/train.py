from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import (
    LABEL_NAMES,
    PoseWindowDataset,
    augment_pose_batch,
    class_weights,
    load_pose_rgb_train,
    macro_f1,
    make_windows,
    set_seed,
    train_validation_indices,
)
from .model import RSCGestureNet, danger_aware_loss


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for x, rgb, y, _ in loader:
        out = model(x.to(device), rgb.to(device))
        probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def train(cfg: dict, data_path: Path, out_dir: Path, device: str) -> None:
    set_seed(int(cfg["seed"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_pose_rgb_train(data_path)
    x, y, boundary, meta, rgb = make_windows(split, int(cfg["window"]), int(cfg["stride"]))
    train_idx, val_idx, val_videos = train_validation_indices(meta, float(cfg["validation"]["val_ratio"]), int(cfg["seed"]))

    train_ds = PoseWindowDataset(x[train_idx], y[train_idx], boundary[train_idx], rgb[train_idx])
    val_ds = PoseWindowDataset(x[val_idx], y[val_idx], boundary[val_idx], rgb[val_idx])
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0)

    model = RSCGestureNet(
        num_joints=int(cfg["num_joints"]),
        num_classes=int(cfg["num_classes"]),
        hidden=int(cfg["hidden"]),
        dropout=float(cfg["dropout"]),
        rgb_dim=int(cfg["rgb_dim"]),
    ).to(device)

    weights = class_weights(y[train_idx], int(cfg["num_classes"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    best_f1, best_state, history = -1.0, None, []
    loss_cfg = cfg.get("loss", {})
    for epoch in range(int(cfg["epochs"])):
        model.train()
        losses = []
        for xb, rb, yb, bb in train_loader:
            xb, rb, yb, bb = xb.to(device), rb.to(device), yb.to(device), bb.to(device)
            out = model(augment_pose_batch(xb, 1.15), rb)
            loss = F.cross_entropy(
                out["logits"],
                yb,
                weight=weights,
                label_smoothing=float(loss_cfg.get("label_smoothing", 0.025)),
            )
            loss = loss + float(loss_cfg.get("danger_weight", 0.18)) * danger_aware_loss(out["logits"], yb)
            if "boundary" in out:
                loss = loss + float(loss_cfg.get("boundary_weight", 0.12)) * F.binary_cross_entropy_with_logits(out["boundary"], bb)
            if "reliability" in out:
                target = (xb[..., 2:3] > 0.45).float()
                rel = out["reliability"].clamp(1e-4, 1 - 1e-4)
                loss = loss + float(loss_cfg.get("reliability_weight", 0.02)) * F.binary_cross_entropy(rel, target)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_probs, val_y = predict(model, val_loader, device)
        val_pred = val_probs.argmax(axis=1)
        val_f1 = macro_f1(val_y, val_pred, int(cfg["num_classes"]))
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_macro_f1": val_f1}
        history.append(row)
        print(f"epoch {epoch + 1:03d}/{cfg['epochs']} loss={row['loss']:.4f} val_macro_f1={val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    split_info = {
        "policy": "internal validation is selected from training videos only",
        "validation_videos": val_videos,
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(val_idx)),
        "official_test_usage": "not used by this training package",
    }
    (out_dir / "internal_validation_split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg,
            "label_names": LABEL_NAMES,
            "history": history,
            "best_val_macro_f1": best_f1,
            "validation_videos": val_videos,
        },
        out_dir / "best_model.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data", default="data/processed/official_pose_rgb/train_pose_rgb.npz")
    parser.add_argument("--out", default="outputs/rsc_gesturenet")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    train(cfg, Path(args.data), Path(args.out), device)

