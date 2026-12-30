import cv2
from pathlib import Path

IMAGE_DIR = Path("dataset/train/images")
LABEL_DIR = Path("dataset/train/labels")
OUTPUT_DIR = Path("dataset/train/overlays")
CLASS_NAMES = [" Coverall\, \Gloves\, \Goggles\, \Mask\]
COLORS = [(0,255,0),(255,0,0),(0,0,255),(0,255,255),(255,0,255),(255,255,0)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_PREFIXES = ["112_", "114_", "116_", "119_"]

for img_path in sorted(IMAGE_DIR.iterdir()):
    if img_path.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}:
        continue
    if TARGET_PREFIXES and not any(img_path.name.startswith(p) for p in TARGET_PREFIXES):
        continue
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    h, w = img.shape[:2]
    label_path = LABEL_DIR / f"{img_path.stem}.txt"
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1, y1 = int((xc - bw/2)*w), int((yc - bh/2)*h)
            x2, y2 = int((xc + bw/2)*w), int((yc + bh/2)*h)
            color = COLORS[cls_id % len(COLORS)]
            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.imwrite(str(OUTPUT_DIR / img_path.name), img)
    print("Saved:", img_path.name)
