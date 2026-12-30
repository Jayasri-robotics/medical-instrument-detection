import glob
import os
import random
import cv2

# Un actual dataset folder path inga update pannikku
IMG_DIR = r"dataset/train/images"
LBL_DIR = r"dataset/train/labels"
OUT_DIR = r"results/label_check_output"

# Gloves = 1, Mask = 3
TARGET_CLASSES = {
    1: ("Gloves", (0, 255, 0)),
    3: ("Mask", (255, 165, 0)),
}
MAX_SAMPLES = 20

os.makedirs(OUT_DIR, exist_ok=True)
label_files = glob.glob(os.path.join(LBL_DIR, "*.txt"))

counts = {cid: 0 for cid in TARGET_CLASSES}
matched_files = []

for lbl_path in label_files:
    has_target = False
    with open(lbl_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    for line in lines:
        parts = line.split()
        cls_id = int(parts[0])
        if cls_id in TARGET_CLASSES:
            counts[cls_id] += 1
            has_target = True
    if has_target:
        matched_files.append(lbl_path)

print("=== Label Counts (Train Set) ===")
print(f"Total label files scanned: {len(label_files)}")
for cid, (name, _) in TARGET_CLASSES.items():
    print(f"Class {cid} ({name}): {counts[cid]} boxes")

samples = random.sample(matched_files, min(MAX_SAMPLES, len(matched_files)))
saved = 0

for lbl_path in samples:
    base = os.path.splitext(os.path.basename(lbl_path))[0]
    img_path = None
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = os.path.join(IMG_DIR, base + ext)
        if os.path.exists(candidate):
            img_path = candidate
            break
    if not img_path:
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w = img.shape[:2]

    with open(lbl_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id not in TARGET_CLASSES:
                continue

            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            name, color = TARGET_CLASSES[cls_id]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img, name, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

    cv2.imwrite(os.path.join(OUT_DIR, os.path.basename(img_path)), img)
    saved += 1

print(f"Saved {saved} annotated sample images to: {OUT_DIR}")