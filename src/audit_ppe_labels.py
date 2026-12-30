
@'
from pathlib import Path
import cv2
import random
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "tiny_visual_review_all_boxes"

CLASSES = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

random.seed(42)
OUTPUT.mkdir(parents=True, exist_ok=True)

def tiny(w, h):
    return w * h < 0.005 or w < 0.01 or h < 0.01

for cid, name in CLASSES.items():
    candidates = []

    for split in ["train", "valid", "test"]:
        labels = DATASET / split / "labels"
        images = DATASET / split / "images"

        for label_file in labels.glob("*.txt"):
            image_path = next(
                (images / (label_file.stem + ext)
                 for ext in [".jpg", ".jpeg", ".png", ".bmp"]
                 if (images / (label_file.stem + ext)).exists()),
                None
            )

            if image_path is None:
                continue

            boxes = []

            for line in label_file.read_text(
                encoding="utf-8"
            ).splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue

                try:
                    class_id = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    continue

                if class_id == cid and w > 0 and h > 0 and tiny(w, h):
                    boxes.append((x, y, w, h))

            if boxes:
                candidates.append((image_path, split, boxes))

    random.shuffle(candidates)
    selected = candidates[:20]

    class_dir = OUTPUT / name
    class_dir.mkdir(parents=True, exist_ok=True)

    tiles = []

    for index, (image_path, split, boxes) in enumerate(selected, 1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        H, W = image.shape[:2]

        for x, y, w, h in boxes:
            x1 = max(0, int((x - w / 2) * W))
            y1 = max(0, int((y - h / 2) * H))
            x2 = min(W - 1, int((x + w / 2) * W))
            y2 = min(H - 1, int((y + h / 2) * H))

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.putText(
            image, f"{name} | {split} | boxes: {len(boxes)}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )

        cv2.imwrite(str(class_dir / f"sample_{index:02d}.jpg"), image)

        tile = cv2.resize(image, (320, 240))
        tiles.append(tile)

    if tiles:
        columns = 4
        rows = math.ceil(len(tiles) / columns)
        blank = 255 * (0 * tiles[0] + 1)
        padded = tiles + [blank.copy() for _ in range(rows * columns - len(tiles))]
        sheet = cv2.vconcat([
            cv2.hconcat(padded[i:i + columns])
            for i in range(0, len(padded), columns)
        ])
        cv2.imwrite(str(OUTPUT / f"{name}_contact_sheet.jpg"), sheet)

    print(f"{name}: {len(selected)} images saved")

print("\nReview folder:", OUTPUT)
print("All tiny boxes for each selected image are displayed.")
print("Original dataset was not modified.")
'@ | Set-Content -Encoding UTF8 src\create_tiny_visual_review.py
