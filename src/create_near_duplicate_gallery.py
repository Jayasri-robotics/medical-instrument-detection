import csv
from pathlib import Path
import cv2
import numpy as np

report = Path("results/near_duplicate_candidates.csv")
output = Path("results/near_duplicate_top20_gallery.jpg")

with report.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: int(r["hash_distance"]))
rows = rows[:20]

W, H = 860, 310
canvas = np.full((H * len(rows), W, 3), 255, dtype=np.uint8)

def load_image(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None

for i, row in enumerate(rows):
    y = i * H

    title = (
        f"PAIR {i+1} | Distance: {row['hash_distance']} | "
        f"{row['split_1']} vs {row['split_2']}"
    )
    cv2.putText(canvas, title, (10, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    for col, key in enumerate(["image_1", "image_2"]):
        path = Path(row[key])
        image = load_image(path)
        x = 10 + col * 425

        if image is not None:
            h, w = image.shape[:2]
            scale = min(410 / w, 235 / h)
            nw, nh = int(w * scale), int(h * scale)
            image = cv2.resize(image, (nw, nh))
            canvas[y + 40:y + 40 + nh, x:x + nw] = image
        else:
            cv2.putText(canvas, "IMAGE LOAD ERROR",
                        (x, y + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)

        filename = path.name[:48]
        cv2.putText(canvas, filename, (x, y + 295),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (0, 0, 0), 1)

cv2.imwrite(str(output), canvas)

print("=" * 55)
print("NEAR-DUPLICATE GALLERY CREATED")
print("=" * 55)
print(f"Pairs displayed: {len(rows)}")
print(f"Output: {output}")
