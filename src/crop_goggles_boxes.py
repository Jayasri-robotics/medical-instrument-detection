from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "goggles_box_crops"
OUT.mkdir(parents=True, exist_ok=True)

samples = [
    "117_png_jpg.rf.4b70bc23a489c327f7e2138588f18cda",
    "133_png_jpg.rf.6f75b2d55377a0465063b7009ada7489",
    "144_png_jpg.rf.647ab9ecc725b50d89966b68e24b402f",
]

for stem in samples:
    image_path = ROOT / "dataset" / "train" / "images" / f"{stem}.jpg"
    label_path = ROOT / "dataset" / "train" / "labels" / f"{stem}.txt"

    image = cv2.imread(str(image_path))
    if image is None or not label_path.exists():
        print("Missing:", stem)
        continue

    h, w = image.shape[:2]
    count = 0

    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5 or int(float(p[0])) != 2:
            continue

        _, x, y, bw, bh = p
        x, y, bw, bh = map(float, (x, y, bw, bh))

        x1, y1 = int((x - bw/2)*w), int((y - bh/2)*h)
        x2, y2 = int((x + bw/2)*w), int((y + bh/2)*h)

        # Add surrounding context around the annotated box
        pad_x = max(20, int((x2-x1) * 1.5))
        pad_y = max(20, int((y2-y1) * 1.5))

        left = max(0, x1-pad_x)
        top = max(0, y1-pad_y)
        right = min(w, x2+pad_x)
        bottom = min(h, y2+pad_y)

        crop = image[top:bottom, left:right].copy()
        cv2.rectangle(crop, (x1-left, y1-top),
                      (x2-left, y2-top), (0,255,0), 2)

        count += 1
        output = OUT / f"{stem}_goggles_{count}.jpg"
        cv2.imwrite(str(output), crop)
        print("Saved:", output)

    print(f"{stem}: {count} Goggles crops")

print("Finished.")
