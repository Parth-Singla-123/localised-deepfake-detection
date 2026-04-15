import argparse
import json
import sys
from pathlib import Path

# Standard libraries
import cv2
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# MediaPipe Import
try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
except ImportError:
    print("CRITICAL: MediaPipe not found. Ensure you are using Python 3.10.")
    sys.exit(1)

def iter_videos(root: Path):
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def extract_frames_fast(video_path: str, every_n: int = 20, num_frames: int = 24):
    """
    EXTREME SPEEDUP:
    1. Read frame.
    2. Resize to 224x224 IMMEDIATELY (EfficientNet size).
       This makes MediaPipe run 5x faster than on 1080p images.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n == 0:
            try:
                # Resize to 224x224 immediately
                frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_NEAREST)
                frames.append(frame)
            except Exception:
                pass
        idx += 1
    cap.release()

    if len(frames) == 0:
        return []

    # Enforce a fixed sequence length to keep training batches stable.
    if num_frames > 0:
        if len(frames) >= num_frames:
            pick = np.linspace(0, len(frames) - 1, num_frames).astype(int)
            frames = [frames[i] for i in pick]
        else:
            last = frames[-1]
            frames = frames + [last.copy() for _ in range(num_frames - len(frames))]

    return frames

def extract_landmarks_mediapipe(frames_bgr, face_mesh_engine):
    T = len(frames_bgr)
    out = np.zeros((T, 468, 3), dtype=np.float32)
    detected = np.zeros((T,), dtype=bool)

    if T == 0:
        return out, detected

    for t, frame_bgr in enumerate(frames_bgr):
        try:
            # Frame is already 224x224, so this is instant
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = frame_rgb.shape
            
            res = face_mesh_engine.process(frame_rgb)
            
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                # Landmarks are normalized (0.0 - 1.0), so we scale to 224
                pts = np.array([[(p.x - 0.5) * w, (p.y - 0.5) * h, p.z * w] for p in lm], dtype=np.float32)
                
                # Center and Normalize
                pts = pts - pts[1:2] 
                std = np.std(pts)
                if std > 1e-6:
                    pts = pts / std
                out[t] = pts
                detected[t] = True
        except Exception:
            continue
    return out, detected

def calculate_yaw_degrees(landmarks_t_v3: np.ndarray) -> float:
    if landmarks_t_v3.size == 0: return 0.0
    valid_frames = np.abs(landmarks_t_v3).sum(axis=(1,2)) > 1e-6
    if not valid_frames.any(): return 0.0
    valid_lm = landmarks_t_v3[valid_frames]
    left, right = valid_lm[:, 234, :], valid_lm[:, 454, :]
    v = right - left
    yaw = np.degrees(np.arctan2(np.abs(v[:, 2]), np.abs(v[:, 0]) + 1e-6))
    return float(np.nanmean(yaw))

def extract_efficientnet_features(frames_bgr, model, device, transform_pipeline):
    T = len(frames_bgr)
    feats = np.zeros((T, 1280), dtype=np.float32)
    if T == 0: return feats

    # Stack all frames into one tensor batch
    tensor_list = []
    valid_indices = []
    
    for t, frame_bgr in enumerate(frames_bgr):
        try:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Already 224x224, just convert
            pil_img = Image.fromarray(frame_rgb)
            img_tensor = transform_pipeline(pil_img)
            tensor_list.append(img_tensor)
            valid_indices.append(t)
        except:
            pass
            
    if not tensor_list: return feats
    
    # Process all frames in one go (Batch Inference)
    batch = torch.stack(tensor_list).to(device)
    
    with torch.no_grad():
        x = model.features(batch)
        x = model.avgpool(x)
        output = torch.flatten(x, 1).cpu().numpy()
        
    for i, idx in enumerate(valid_indices):
        feats[idx] = output[i]
        
    return feats

def label_from_path(video_path: Path, ds_type: str, dfdc_labels: dict | None = None) -> int:
    if ds_type == "ffpp":
        return 0 if "original" in [p.lower() for p in video_path.parts] else 1
    if ds_type == "dfdc_hard" and dfdc_labels:
        lbl = str(dfdc_labels.get(video_path.name, "")).upper()
        if "FAKE" in lbl: return 1
        if "REAL" in lbl: return 0
    return 0

def load_dfdc_labels(train_sample_dir: Path) -> dict:
    json_files = list(train_sample_dir.glob("*.json"))
    if not json_files: return {}
    with open(json_files[0], "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {k: v.get("label", v) if isinstance(v, dict) else v for k, v in meta.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffpp_dir", type=str)
    ap.add_argument("--dfdc_dir", type=str)
    ap.add_argument("--out_dir", type=str, default="processed_data")
    ap.add_argument("--every_n", type=int, default=25, help="High number = Faster speed. 25 is safe.")
    ap.add_argument("--num_frames", type=int, default=24, help="Fixed sequence length per video after sampling.")
    ap.add_argument("--yaw_thresh", type=float, default=5.0)
    ap.add_argument("--min_visible_ratio", type=float, default=0.6, help="Minimum fraction of sampled frames where face landmarks are detected.")
    ap.add_argument("--min_detected_frames", type=int, default=8, help="Minimum detected-face frames required to keep a sample.")
    ap.add_argument("--verbose_errors", action="store_true", help="Print per-video errors instead of silently skipping.")
    args = ap.parse_args()

    # Integrated Graphics usually run faster on CPU for small batches than forcing CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Device: {device} | Sampling every {args.every_n} frames | "
        f"Fixed length: {args.num_frames} | Resizing to 224x224"
    )
    
    # Init Model
    weights = EfficientNet_B0_Weights.DEFAULT
    eff_transforms = weights.transforms()
    eff = efficientnet_b0(weights=weights).to(device).eval()

    datasets = []
    if args.ffpp_dir: datasets.append({"path": Path(args.ffpp_dir), "type": "ffpp"})
    if args.dfdc_dir: 
        p = Path(args.dfdc_dir) / "train_sample_videos"
        datasets.append({"path": p, "type": "dfdc_hard", "labels": load_dfdc_labels(p)})

    safe_mkdir(Path(args.out_dir) / "train" / "visual")
    safe_mkdir(Path(args.out_dir) / "train" / "geometry")
    safe_mkdir(Path(args.out_dir) / "train" / "meta")

    all_videos = []
    for ds in datasets:
        for vp in iter_videos(ds["path"]):
            all_videos.append((ds, vp))
    
    print(f"Found {len(all_videos)} videos.")
    
    saved = 0
    # MediaPipe Engine
    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, 
        refine_landmarks=True, 
        min_detection_confidence=0.5,
        static_image_mode=False 
    ) as fm:
        for idx, (ds, vp) in enumerate(tqdm(all_videos)):
            try:
                base_name = f"{'DFDC' if ds['type']=='dfdc_hard' else 'FFPP'}_{vp.stem}"
                
                # 1. Extract Frames (Resized to 224x224 + fixed length)
                frames = extract_frames_fast(str(vp), args.every_n, args.num_frames)
                if not frames: continue

                # 2. Geometry (Fast on small images)
                geom, detected = extract_landmarks_mediapipe(frames, fm)
                if not detected.any(): continue

                detected_frames = int(detected.sum())
                visible_ratio = float(detected.mean())
                if detected_frames < args.min_detected_frames:
                    continue
                if visible_ratio < args.min_visible_ratio:
                    continue

                yaw = calculate_yaw_degrees(geom)

                if ds["type"] == "dfdc_hard":
                    if yaw <= args.yaw_thresh: continue

                # 3. Visual Features (Batched)
                visual = extract_efficientnet_features(frames, eff, device, eff_transforms)
                if visual.shape[0] == 0: continue
                # Zero-out visual embeddings for frames where geometry was not detected.
                visual[~detected] = 0.0
                
                label = label_from_path(vp, ds["type"], ds.get("labels"))
                
                # 4. Save
                split = Path(args.out_dir) / "train"
                np.save(split / "visual" / f"{base_name}.npy", visual)
                np.save(split / "geometry" / f"{base_name}.npy", geom)
                with open(split / "meta" / f"{base_name}.json", "w") as f:
                    json.dump(
                        {
                            "label": label,
                            "yaw": yaw,
                            "visible_ratio": visible_ratio,
                            "detected_frames": detected_frames,
                            "total_frames": int(len(frames)),
                        },
                        f,
                    )
                saved += 1
            except Exception as e:
                if args.verbose_errors:
                    print(f"[WARN] Failed to process {vp}: {e}")
                continue

    print(f"Finished! Saved {saved} videos.")

if __name__ == "__main__":
    main()