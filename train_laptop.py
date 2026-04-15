import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from models.fusion_detector import FusedDeepfakeDetector


class FeatureDataset(Dataset):
    """
    Loads cached pairs:
      processed_data/{split}/visual/{name}.npy      -> (T, 1280)
      processed_data/{split}/geometry/{name}.npy    -> (T, 468, 3)
      processed_data/{split}/meta/{name}.json       -> {"label": 0/1, ...}
    """
    def __init__(self, root: str, split: str = "train"):
        self.root = Path(root)
        self.split = split
        self.vis_dir = self.root / split / "visual"
        self.geo_dir = self.root / split / "geometry"
        self.meta_dir = self.root / split / "meta"

        self.names = []
        if not self.vis_dir.exists() or not self.geo_dir.exists():
            raise FileNotFoundError(f"Missing {self.vis_dir} or {self.geo_dir}")

        for p in self.vis_dir.glob("*.npy"):
            name = p.stem
            if (self.geo_dir / f"{name}.npy").exists() and (self.meta_dir / f"{name}.json").exists():
                self.names.append(name)

        if len(self.names) == 0:
            raise RuntimeError(f"No paired features found in {self.vis_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        visual = np.load(self.vis_dir / f"{name}.npy")      # (T,1280)
        geom = np.load(self.geo_dir / f"{name}.npy")        # (T,468,3)
        with open(self.meta_dir / f"{name}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        label = int(meta.get("label", 0))

        visual_t = torch.from_numpy(visual).float()
        geom_t = torch.from_numpy(geom).float()
        y = torch.tensor(label, dtype=torch.long)
        return visual_t, geom_t, y


def _pad_time(tensor: torch.Tensor, target_t: int) -> torch.Tensor:
    cur_t = tensor.shape[0]
    if cur_t >= target_t:
        return tensor
    pad_shape = (target_t - cur_t,) + tuple(tensor.shape[1:])
    pad = torch.zeros(pad_shape, dtype=tensor.dtype)
    return torch.cat([tensor, pad], dim=0)


def collate_feature_batch(batch):
    visuals, geoms, labels = zip(*batch)
    lengths = torch.tensor([v.shape[0] for v in visuals], dtype=torch.long)
    max_t = int(lengths.max().item())
    visual_b = torch.stack([_pad_time(v, max_t) for v in visuals], dim=0)
    geom_b = torch.stack([_pad_time(g, max_t) for g in geoms], dim=0)
    labels_b = torch.stack(labels, dim=0)
    return visual_b, geom_b, labels_b, lengths


def accuracy(logits, y):
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="processed_data", help="Root folder containing train/visual, train/geometry, train/meta.")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--use_cross_attention", action="store_true", help="Enable cross-attention fusion.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_ckpt", type=str, default="best_fused_detector.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full = FeatureDataset(args.data_root, split="train")
    n = len(full)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_feature_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_feature_batch,
    )

    model = FusedDeepfakeDetector(use_cross_attention=args.use_cross_attention).to(device)
    
    # Use weighted loss for class imbalance
    # Count labels to compute weights
    labels_all = []
    for i in range(len(full)):
        _, _, y = full[i]
        labels_all.append(y.item())
    labels_all = np.array(labels_all)
    n_real = (labels_all == 0).sum()
    n_fake = (labels_all == 1).sum()
    total = len(labels_all)
    if n_real > 0 and n_fake > 0:
        weight_real = total / (2 * n_real)
        weight_fake = total / (2 * n_fake)
        class_weights = torch.tensor([weight_real, weight_fake], dtype=torch.float32).to(device)
        print(f"Class weights: Real={weight_real:.3f}, Fake={weight_fake:.3f}")
    else:
        class_weights = None
    
    crit = torch.nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3, verbose=True)

    best_val_acc = -1.0
    patience_counter = 0
    max_patience = 5
    
    print(f"\nTraining on {len(train_ds)} samples, validating on {len(val_ds)} samples")
    print(f"Model: FusedDeepfakeDetector (cross_attention={args.use_cross_attention})")
    print(f"Device: {device}, Batch size: {args.batch_size}, LR: {args.lr}\n")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        for visual, geom, y, lengths in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            visual = visual.to(device)
            geom = geom.to(device)
            y = y.to(device)
            lengths = lengths.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(visual, geom, lengths=lengths)
            loss = crit(logits, y)
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += loss.item()
            train_acc += accuracy(logits.detach(), y.detach())
        train_loss /= max(1, len(train_loader))
        train_acc /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for visual, geom, y, lengths in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                visual = visual.to(device)
                geom = geom.to(device)
                y = y.to(device)
                lengths = lengths.to(device)
                logits = model(visual, geom, lengths=lengths)
                loss = crit(logits, y)
                val_loss += loss.item()
                val_acc += accuracy(logits, y)
        val_loss /= max(1, len(val_loader))
        val_acc /= max(1, len(val_loader))

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "model": model.state_dict(), 
                "val_acc": best_val_acc, 
                "epoch": epoch,
                "args": vars(args)
            }, args.out_ckpt)
            print(f"✓ Saved best checkpoint to {args.out_ckpt} (val_acc={best_val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {max_patience} epochs)")
                break

    print(f"Done. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()



