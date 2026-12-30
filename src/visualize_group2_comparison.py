
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

items = [
    {
        "name": "TRAIN - 2 boxes",
        "image": ROOT / "dataset/train/images/gozluk_056_jpg.rf.0de21649160211940314595162fe28f5.jpg",
        "label": ROOT / "dataset/train/labels/gozluk_056_jpg.rf.0de21649160211940314595162fe28f5.txt"
    },
    {
        "name": "VALID - 7 boxes",
        "image": ROOT / "dataset/valid/images/gozluk_056_jpg.rf.1dc955fddae19b2a632afcb1abdccb53.jpg",
        "label": ROOT / "dataset/valid/labels/gozluk_056_jpg.rf.1dc955fddae19b2a632afcb1abdccb53.txt"
    }
]

output_dir = ROOT / "results/group2_visual_check"
output_dir.mkdir(parents=True, exist_ok=True)

for item in items:
    image = cv2.imread(str(item["image"]))

    if image is None:
        print("Image not found:", item["image"])
        continue

    height, width = image.shape[:2]

    with open(item["label"], "r") as file:
        lines = file.readlines()

    for line in lines:
        values = line.strip().split()

        if len(values) != 5:
            continue

        class_id, xc, yc, bw, bh = map(float, values)

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"Class {int(class_id)}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    output = output_dir / f"{item['name'].replace(' ', '_')}.jpg"
    cv2.imwrite(str(output), image)

    print("Saved:", output)

print("\nVisual comparison completed.")
