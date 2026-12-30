from pathlib import Path
import cv2
import random
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "tiny_visual_review_v2"

CLASSES = {
    0: "Coverall",
    1: "Gloves",
    2: "Goggles",
    3: "Mask"
}

random.seed(42)
OUTPUT.mkdir(parents=True, exist_ok=True)

for cid, name in CLASSES.items():
    candidates = []

    for split in ["train", "valid", "test"]:
        label_dir = DATASET / split / "labels"
        image_dir = DATASET / split / "images"

        for label_file in label_dir.glob("*.txt"):
            image_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                p = image_dir / (label_file.stem + ext)
                if p.exists():
                    image_path = p
                    break

            if image_path is None:
                continue

            boxes = []
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue

                try:
                    class_id = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    continue

                if class_id == cid and w > 0 and h > 0:
                    if w*h < 0.005 or w < 0.01 or h < 0.01:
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
            x1 = max(0, int((x-w/2)*W))
            y1 = max(0, int((y-h/2)*H))
            x2 = min(W-1, int((x+w/2)*W))
            y2 = min(H-1, int((y+h/2)*H))

            cv2.rectangle(image, (x1,y1), (x2,y2), (0,0,255), 2)

        cv2.putText(
            image, f"{name} | {split} | Tiny boxes: {len(boxes)}",
            (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2
        )

        cv2.imwrite(str(class_dir / f"sample_{index:02d}.jpg"), image)
        tiles.append(cv2.resize(image, (320,240)))

    if tiles:
        columns = 4
        rows = math.ceil(len(tiles)/columns)
        blank = 255 * (tiles[0] * 0 + 1)
        tiles += [blank.copy() for _ in range(rows*columns-len(tiles))]
        sheet = cv2.vconcat([
            cv2.hconcat(tiles[i:i+columns])
            for i in range(0,len(tiles),columns)
        ])
        cv2.imwrite(str(OUTPUT / f"{name}_contact_sheet.jpg"), sheet)

    print(f"{name}: {len(selected)} images saved")

print("Review folder:", OUTPUT)
print("All tiny boxes per selected image are drawn.")
