from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "one_goggles_test.jpg"

# Goggles class ID = 2
for split in ["train", "valid", "test"]:
    label_dir = DATASET / split / "labels"
    image_dir = DATASET / split / "images"

    for label_file in sorted(label_dir.glob("*.txt")):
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
                cid = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                continue

            if cid == 2 and w > 0 and h > 0:
                if w*h < 0.005 or w < 0.01 or h < 0.01:
                    boxes.append((x, y, w, h))

        if not boxes:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        H, W = image.shape[:2]

        for x, y, w, h in boxes:
            x1 = max(0, int((x-w/2)*W))
            y1 = max(0, int((y-h/2)*H))
            x2 = min(W-1, int((x+w/2)*W))
            y2 = min(H-1, int((y+h/2)*H))

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 0, 255), 2
            )

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUTPUT), image)

        print("Split:", split)
        print("Image:", image_path.name)
        print("Tiny Goggles boxes:", len(boxes))
        print("Saved:", OUTPUT)

        raise SystemExit

print("No tiny Goggles image found.")
