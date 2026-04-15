import json
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from models.fusion_detector import FusedDeepfakeDetector


def calculate_yaw_degrees(landmarks_t_v3: np.ndarray) -> float:
    """
    Same rough yaw estimate used in preprocess:
    uses landmarks 234 and 454 (cheeks).
    Returns absolute yaw in degrees.
    """
    left = landmarks_t_v3[:, 234, :]
    right = landmarks_t_v3[:, 454, :]
    v = right - left
    dx = v[:, 0]
    dz = v[:, 2]
    yaw = np.degrees(np.arctan2(np.abs(dz), np.abs(dx) + 1e-6))
    yaw = float(np.nanmean(yaw))
    if np.isnan(yaw):
        return 0.0
    return yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="processed_data", help="Root containing split/visual, split/geometry, split/meta.")
    ap.add_argument("--split", type=str, default="train", help="Which split folder to use (e.g., train or test).")
    ap.add_argument("--ckpt", type=str, default="best_fused_detector.pt", help="Checkpoint from train_laptop.py")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_root)
    vis_dir = root / args.split / "visual"
    geo_dir = root / args.split / "geometry"
    meta_dir = root / args.split / "meta"

    ckpt = torch.load(args.ckpt, map_location=device)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    model = FusedDeepfakeDetector(use_cross_attention=bool(ckpt_args.get("use_cross_attention", False))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    names = [p.stem for p in vis_dir.glob("*.npy") if (geo_dir / f"{p.stem}.npy").exists() and (meta_dir / f"{p.stem}.json").exists()]
    if len(names) == 0:
        raise RuntimeError(f"No test samples found in {vis_dir}")

    bins = {
        "Easy(Frontal)<10": [],
        "Medium(10-30)": [],
        "Hard(Side)>30": [],
    }

    y_true = {k: [] for k in bins}
    y_score = {k: [] for k in bins}

    for name in tqdm(names, desc="Evaluating"):
        visual = np.load(vis_dir / f"{name}.npy")   # (T,1280)
        geom = np.load(geo_dir / f"{name}.npy")     # (T,468,3)
        with open(meta_dir / f"{name}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        label = int(meta.get("label", 0))

        yaw = calculate_yaw_degrees(geom)
        if yaw < 10:
            key = "Easy(Frontal)<10"
        elif yaw <= 30:
            key = "Medium(10-30)"
        else:
            key = "Hard(Side)>30"

        v_t = torch.from_numpy(visual).float().unsqueeze(0).to(device)  # (1,T,1280)
        g_t = torch.from_numpy(geom).float().unsqueeze(0).to(device)    # (1,T,468,3)

        with torch.no_grad():
            logits = model(v_t, g_t)
            prob_fake = torch.softmax(logits, dim=1)[0, 1].item()
            pred = int(torch.argmax(logits, dim=1).item())

        y_true[key].append(label)
        y_score[key].append(prob_fake)

    # Overall metrics
    all_y_true = []
    all_y_score = []
    for key in bins:
        all_y_true.extend(y_true[key])
        all_y_score.extend(y_score[key])
    
    if len(all_y_true) > 0:
        all_y_true = np.array(all_y_true, dtype=np.int64)
        all_y_score = np.array(all_y_score, dtype=np.float32)
        overall_acc = float(((all_y_score >= 0.5).astype(np.int64) == all_y_true).mean())
        overall_auc = None
        if len(np.unique(all_y_true)) == 2:
            overall_auc = float(roc_auc_score(all_y_true, all_y_score))
            print(f"\n{'='*60}")
            print(f"OVERALL METRICS: Accuracy={overall_acc:.4f} | AUC={overall_auc:.4f}")
            print(f"{'='*60}")
    
    print("\nPose-bin metrics (Accuracy + AUC)")
    print("-" * 60)
    for key in bins:
        ys = np.array(y_true[key], dtype=np.int64)
        ps = np.array(y_score[key], dtype=np.float32)
        if len(ys) == 0:
            print(f"- {key}: n=0 (no samples)")
            continue
        acc = float(((ps >= 0.5).astype(np.int64) == ys).mean())
        auc = None
        # AUC requires both classes present
        if len(np.unique(ys)) == 2:
            auc = float(roc_auc_score(ys, ps))
            print(f"- {key}: n={len(ys):4d} | acc={acc:.4f} | auc={auc:.4f}")
        else:
            print(f"- {key}: n={len(ys):4d} | acc={acc:.4f} | auc=N/A (single-class bin)")
    print("-" * 60)


if __name__ == "__main__":
    main()



