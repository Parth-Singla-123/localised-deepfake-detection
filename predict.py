import argparse
from pathlib import Path

import numpy as np
import torch

from models.fusion_detector import FusedDeepfakeDetector


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: str) -> None:
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual_npy", type=str, required=True, help="Path to visual feature file (.npy), shape (T,1280)")
    ap.add_argument("--geometry_npy", type=str, required=True, help="Path to geometry feature file (.npy), shape (T,468,3)")
    ap.add_argument("--ckpt", type=str, default="best_fused_detector.pt")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--use_cross_attention", action="store_true")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    visual_path = Path(args.visual_npy)
    geometry_path = Path(args.geometry_npy)
    if not visual_path.exists() or not geometry_path.exists():
        raise FileNotFoundError("Both --visual_npy and --geometry_npy must exist.")

    visual = np.load(visual_path).astype(np.float32)
    geom = np.load(geometry_path).astype(np.float32)

    model = FusedDeepfakeDetector(use_cross_attention=args.use_cross_attention).to(device)
    load_checkpoint(model, args.ckpt, device)
    model.eval()

    with torch.no_grad():
        v_t = torch.from_numpy(visual).unsqueeze(0).to(device)
        g_t = torch.from_numpy(geom).unsqueeze(0).to(device)
        logits = model(v_t, g_t)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred = int(np.argmax(probs))
    label = "fake" if pred == 1 else "real"
    print(f"Prediction: {label} | P(real)={probs[0]:.4f} P(fake)={probs[1]:.4f}")


if __name__ == "__main__":
    main()