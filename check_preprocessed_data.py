"""
Quick diagnostic script to check if preprocessed data exists and what went wrong.
"""
import os
from pathlib import Path

def check_preprocessed_data(data_root="processed_data"):
    root = Path(data_root)
    
    print("="*60)
    print("CHECKING PREPROCESSED DATA")
    print("="*60)
    
    if not root.exists():
        print(f"\n❌ ERROR: Directory '{root.absolute()}' does not exist!")
        print("   The preprocessing script may not have run or failed silently.")
        return
    
    print(f"\n✓ Found directory: {root.absolute()}")
    
    train_dir = root / "train"
    if not train_dir.exists():
        print(f"\n❌ ERROR: '{train_dir}' does not exist!")
        print("   No training data was created.")
        return
    
    vis_dir = train_dir / "visual"
    geo_dir = train_dir / "geometry"
    meta_dir = train_dir / "meta"
    
    print(f"\nChecking subdirectories:")
    print(f"  visual:   {vis_dir.exists()} ({len(list(vis_dir.glob('*.npy'))) if vis_dir.exists() else 0} files)")
    print(f"  geometry: {geo_dir.exists()} ({len(list(geo_dir.glob('*.npy'))) if geo_dir.exists() else 0} files)")
    print(f"  meta:    {meta_dir.exists()} ({len(list(meta_dir.glob('*.json'))) if meta_dir.exists() else 0} files)")
    
    if vis_dir.exists():
        npy_files = list(vis_dir.glob("*.npy"))
        if len(npy_files) == 0:
            print(f"\n❌ ERROR: No .npy files found in {vis_dir}")
            print("   Possible causes:")
            print("   1. All videos were filtered out (DFDC yaw threshold)")
            print("   2. Silent exceptions during processing")
            print("   3. Disk full or permission issues")
            print("   4. Path/encoding issues with filenames")
        else:
            print(f"\n✓ Found {len(npy_files)} processed videos")
            print(f"\nFirst 5 files:")
            for f in npy_files[:5]:
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"  - {f.name} ({size_mb:.2f} MB)")
            
            # Check if geometry files match
            geo_files = list(geo_dir.glob("*.npy")) if geo_dir.exists() else []
            if len(geo_files) != len(npy_files):
                print(f"\n⚠ WARNING: Mismatch! {len(npy_files)} visual files but {len(geo_files)} geometry files")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    import sys
    data_root = sys.argv[1] if len(sys.argv) > 1 else "processed_data"
    check_preprocessed_data(data_root)

