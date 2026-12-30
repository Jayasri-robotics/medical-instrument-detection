from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "results" / "one_gloves_test.jpg"

for split in ["train", "valid", "test"]:
    for label_file in sorted((DATASET / split / "labels").glob("*.txt")):
        image_dir = DATASET / split / "images"
        image_path = next(
            (image_dir / (label_file.stem + ext)
             for ext in [".jpg", ".jpeg", ".png", ".bmp"]
             if (image_dir / (label_file.stem + ext)).exists()),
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

            if cid == 1 and w > 0 and h > 0 and (
                w*h < 0.005 or w < 0.01 or h < 0.01
            ):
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
            cv2.rectangle(image, (x1,y1), (x2,y2), (0,0,255), 2)

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUTPUT), image)
        print("Image:", image_path.name)
        print("Tiny Gloves boxes:", len(boxes))
        print("Saved:", OUTPUT)
        break
    else:
        continue
    break
