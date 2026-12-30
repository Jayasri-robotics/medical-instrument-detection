from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "goggles_manual_check"
OUTPUT.mkdir(parents=True, exist_ok=True)

count = 0

for split in ["train", "valid", "test"]:
    labels = DATASET / split / "labels"
    images = DATASET / split / "images"

    for label_file in sorted(labels.glob("*.txt")):
        image_path = next(
            (images / (label_file.stem + ext)
             for ext in [".jpg", ".jpeg", ".png", ".bmp"]
             if (images / (label_file.stem + ext)).exists()),
            None
        )

        if image_path is None:
            continue

        boxes = []
        for line in label_file.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            try:
                cid = int(float(p[0]))
                x, y, w, h = map(float, p[1:])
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
            cv2.rectangle(image, (x1,y1), (x2,y2), (0,0,255), 3)

        output_file = OUTPUT / f"{split}_{image_path.name}"
        cv2.imwrite(str(output_file), image)

        count += 1
        print(f"{count}. {split} | {image_path.name} | Boxes: {len(boxes)}")

        if count == 3:
            break

    if count == 3:
        break

print("Saved images:", OUTPUT)
