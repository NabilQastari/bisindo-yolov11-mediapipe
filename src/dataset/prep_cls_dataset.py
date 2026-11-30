"""
prep_cls_dataset.py: Prepares unified multi-signer 26-class dataset for YOLOv11n-cls
and writes a deterministic split manifest shared with the Landmark MLP trainer.

Sources combined automatically when present:
1. Citra BISINDO (312 close-up images, 12/class)
2. Binus BISINDO (520 real-bedroom webcam images, 20/class -> cropped via MediaPipe square ROI!)
3. Custom Webcam Calibration (data/custom_bisindo/<A..Z>, optional)
"""

import sys
import json
import shutil
import random
from pathlib import Path
from typing import Dict
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.dual_hand_detector import DualHandDetector
from src.dataset.live_sim import detect_and_crop, generate_live_cls_variants

BISINDO_CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def _save_cls_image(
    img,
    dst: Path,
    detector: DualHandDetector,
    crop_if_wide: bool,
    target_size: int
) -> bool:
    if img is None:
        return False
    h, w = img.shape[:2]
    if crop_if_wide and abs(w - h) > max(w, h) * 0.12:
        crop, _ = detect_and_crop(detector, img, padding=0.35, out_size=target_size)
        if crop is not None:
            cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return True
        # Fallback center square crop if MediaPipe missed
        side = min(w, h)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        img = img[y0:y0 + side, x0:x0 + side]

    if target_size and (img.shape[0] != target_size or img.shape[1] != target_size):
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def prepare_bisindo_cls_dataset(
    base_source_dir: str = r"E:\Semester 5\C&V\Dataset\data 1\Citra BISINDO",
    binus_source_dir: str = str(PROJECT_ROOT / "data" / "raw" / "binus_bisindo" / "collectedimages"),
    custom_source_dir: str = str(PROJECT_ROOT / "data" / "custom_bisindo"),
    output_dir: str = str(PROJECT_ROOT / "data" / "bisindo_cls"),
    target_size: int = 224,
    seed: int = 42,
    live_variants: int = 2
) -> Dict[str, any]:
    """
    Creates data/bisindo_cls/{train,val}/{A..Z} combining Citra BISINDO, Binus BISINDO,
    and optional custom webcam captures, with zero train/val leakage.
    """
    rng = random.Random(seed)
    base_path = Path(base_source_dir)
    binus_path = Path(binus_source_dir)
    custom_path = Path(custom_source_dir)
    out_path = Path(output_dir)

    if not base_path.exists() and not binus_path.exists() and not custom_path.exists():
        raise FileNotFoundError(
            "Tidak ada dataset ditemukan. Sediakan Citra BISINDO, Binus BISINDO, "
            "atau rekam sampel menggunakan run_collect.bat."
        )

    if out_path.exists():
        shutil.rmtree(out_path)

    for split in ("train", "val"):
        for cls_name in BISINDO_CLASSES:
            (out_path / split / cls_name).mkdir(parents=True, exist_ok=True)

    detector = DualHandDetector(
        static_image_mode=True, max_num_hands=2,
        min_detection_confidence=0.20, min_presence_confidence=0.20
    )

    manifest = {"classes": BISINDO_CLASSES, "train": [], "val": []}
    stats = {
        "train_base": 0, "val_base": 0,
        "train_binus": 0, "val_binus": 0,
        "train_custom": 0, "val_custom": 0
    }

    sources = [
        ("base", base_path, 2, False),      # 12 -> 10 train, 2 val (already square close-up)
        ("binus", binus_path, 4, True),     # 20 -> 16 train, 4 val (640x480 webcam -> MediaPipe ROI crop)
        ("custom", custom_path, 0, False),  # custom webcam captures (already 224x224 ROI)
    ]

    for cls_name in BISINDO_CLASSES:
        for tag, root_dir, fixed_val, crop_wide in sources:
            cls_dir = root_dir / cls_name
            if not cls_dir.exists():
                continue
            imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
            if not imgs:
                continue
            rng.shuffle(imgs)

            if tag == "custom":
                n_val = max(1, int(round(len(imgs) * 0.15))) if len(imgs) >= 5 else 0
            else:
                n_val = min(fixed_val, max(1, len(imgs) // 5)) if len(imgs) >= 5 else 0

            val_imgs = imgs[:n_val]
            train_imgs = imgs[n_val:]

            for split, items in [("train", train_imgs), ("val", val_imgs)]:
                key = f"{split}_{tag}"
                for idx, src in enumerate(items):
                    dst = out_path / split / cls_name / f"{tag}_{idx:03d}_{src.stem}.jpg"
                    img = cv2.imread(str(src))
                    if _save_cls_image(img, dst, detector, crop_wide, target_size):
                        manifest[split].append({
                            "class": cls_name, "src": str(src), "dst": str(dst), "domain": tag
                        })
                        stats[key] += 1

    detector.close()

    manifest_path = out_path / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    stats["train_live"] = 0
    if live_variants > 0:
        print(f"Generating live-simulated ROI variants ({live_variants} per train image)...")
        stats["train_live"] = generate_live_cls_variants(manifest["train"], out_path, live_variants, seed=seed)
        print(f"Live-simulated crops saved: {stats['train_live']}")

    total_train = stats["train_base"] + stats["train_binus"] + stats["train_custom"] + stats["train_live"]
    total_val = stats["val_base"] + stats["val_binus"] + stats["val_custom"]
    print(f"Prepared BISINDO classification dataset at: {out_path}")
    print(f"Train images: {total_train} (base={stats['train_base']}, binus={stats['train_binus']}, custom={stats['train_custom']}, live_sim={stats['train_live']})")
    print(f"Val images:   {total_val} (base={stats['val_base']}, binus={stats['val_binus']}, custom={stats['val_custom']})")
    print(f"Split manifest saved to: {manifest_path}")
    return {"stats": stats, "manifest_path": str(manifest_path)}


if __name__ == "__main__":
    prepare_bisindo_cls_dataset()
