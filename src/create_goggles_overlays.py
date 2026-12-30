from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "goggles_manual_overlays"
OUT.mkdir(parents=True, exist_ok=True)

samples = [
    "117_png_jpg.rf.4b70bc23a489c327f7e2138588f18cda",
    "133_png_jpg.rf.6f75b2d55377a0465063b7009ada7489",
    "144_png_jpg.rf.647ab9ecc725b50d89966b68e24b402f",
]

classes = ["Coverall", "Gloves", "Goggles", "Mask"]

for stem in samples:
    image_path = ROOT / "dataset" / "train" / "images" / f"{stem}.jpg"
    label_path = ROOT / "dataset" / "train" / "labels" / f"{stem}.txt"

    image = cv2.imread(str(image_path))
    if image is None or not label_path.exists():
        print(f"Missing image or label: {stem}")
        continue

    h, w = image.shape[:2]

    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue

        cls = int(float(p[0]))
        x, y, bw, bh = map(float, p[1:])

        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)

        name = classes[cls] if 0 <= cls < len(classes) else f"Class {cls}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{name} ({cls})", (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    output = OUT / f"{stem}_overlay.jpg"
    cv2.imwrite(str(output), image)
    print(f"Saved: {output}")

